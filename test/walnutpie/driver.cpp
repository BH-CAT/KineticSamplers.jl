// Runs walnutpie with scripted random draws, for comparison with the Julia implementation.
// Reads a whitespace-separated problem description on stdin (see `write_problem` in
// compare_walnutpie.jl) and writes one line per transition or warmup iteration.
//
// Mode `transition`: fixed step size (or Adam updated by every macro step, without mass
// adaptation); each line is
//   depth logp step_size num_alphas alphas... theta...
// where `step_size` is the macro step size used and `alphas` are the acceptance statistics
// reported to the step-size adapter during the transition.
//
// Mode `warmup`: walnutpie's AdaptiveWalnuts; each line is
//   step_size min_micro_steps logp inv_mass... theta...
// with the adaptation state after the iteration and the inverse mass used during it.

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

#include <Eigen/Dense>

#include "walnutpie/adam.hpp"
#include "walnutpie/util.hpp"

struct Scripted {
  using result_type = std::uint64_t;
  static constexpr result_type min() { return 0; }
  static constexpr result_type max() { return ~result_type{0}; }
  result_type operator()() { throw std::logic_error("Scripted has no bit stream"); }

  std::vector<double> normals;
  std::vector<int> directions;
  std::vector<double> uniforms;
  std::size_t next_normal = 0;
  std::size_t next_direction = 0;
  std::size_t next_uniform = 0;
};

namespace walnutpie::detail {

template <>
class Random<Scripted> {
 public:
  explicit Random(Scripted& script) : script_(script) {}

  double uniform_real_01() { return script_.uniforms.at(script_.next_uniform++); }

  bool uniform_binary() { return script_.directions.at(script_.next_direction++) != 0; }

  Eigen::VectorXd standard_normal(Eigen::Index n) {
    Eigen::VectorXd z(n);
    for (Eigen::Index i = 0; i < n; ++i) {
      z(i) = script_.normals.at(script_.next_normal++);
    }
    return z;
  }

  Scripted& rng() { return script_; }

 private:
  Scripted& script_;
};

}  // namespace walnutpie::detail

#include "walnutpie/adaptive_walnuts.hpp"
#include "walnutpie/walnuts.hpp"

struct RecordingAdapter {
  walnutpie::detail::Adam adam;
  bool adapt;
  std::vector<double> alphas;

  void operator()(double alpha) {
    alphas.push_back(alpha);
    if (adapt) {
      adam(alpha);
    }
  }

  double step_size() const { return adam.step_size(); }
};

struct Handler {
  Eigen::VectorXd theta;
  double logp = 0;
  Eigen::VectorXd inv_mass;

  void on_sample(const Eigen::VectorXd&, double) {}
  void on_warmup(const Eigen::VectorXd& x, double lp, double, const Eigen::VectorXd& m) {
    theta = x;
    logp = lp;
    inv_mass = m;
  }
  void on_warmup_complete(double, const Eigen::VectorXd&) {}
  void on_logp_exception(const Eigen::VectorXd&, const std::exception& e) noexcept {
    std::fprintf(stderr, "log density threw: %s\n", e.what());
    std::abort();
  }
};

template <typename T>
static std::vector<T> read_vector(std::istream& in) {
  std::size_t n;
  in >> n;
  std::vector<T> v(n);
  for (auto& x : v) {
    in >> x;
  }
  return v;
}

static Eigen::VectorXd to_eigen(const std::vector<double>& v) {
  return Eigen::Map<const Eigen::VectorXd>(v.data(), static_cast<Eigen::Index>(v.size()));
}

static void print_vector(const Eigen::VectorXd& v) {
  for (Eigen::Index i = 0; i < v.size(); ++i) {
    std::printf(" %.17g", v(i));
  }
}

int main() {
  std::string mode, target;
  std::cin >> mode >> target;
  Eigen::VectorXd scales = to_eigen(read_vector<double>(std::cin));
  Eigen::VectorXd inv_mass = to_eigen(read_vector<double>(std::cin));
  Eigen::VectorXd theta = to_eigen(read_vector<double>(std::cin));
  double step;
  std::size_t max_depth, max_step_halvings, min_micro_steps, num_transitions;
  double max_error;
  int adapt;
  double target_accept, learning_rate, gradient_decay, sq_gradient_decay, stabilization,
      learning_rate_decay, mass_init_count, max_macro_steps_target;
  std::cin >> step >> max_depth >> max_step_halvings >> min_micro_steps >> max_error >>
      num_transitions >> adapt >> target_accept >> learning_rate >> gradient_decay >>
      sq_gradient_decay >> stabilization >> learning_rate_decay >> mass_init_count >>
      max_macro_steps_target;

  Scripted script;
  script.normals = read_vector<double>(std::cin);
  script.directions = read_vector<int>(std::cin);
  script.uniforms = read_vector<double>(std::cin);
  if (!std::cin) {
    throw std::runtime_error("failed to read the problem description");
  }

  auto gaussian = [&](const Eigen::VectorXd& x, double& logp, Eigen::VectorXd& grad) {
    Eigen::ArrayXd z = x.array() / scales.array();
    logp = -0.5 * z.square().sum();
    grad = -(z / scales.array()).matrix();
  };
  auto funnel = [](const Eigen::VectorXd& x, double& logp, Eigen::VectorXd& grad) {
    double v = x(0);
    Eigen::Index n = x.size() - 1;
    auto rest = x.tail(n).array();
    double precision = std::exp(-v);
    double sum_sq = rest.square().sum();
    logp = -v * v / 18 - static_cast<double>(n) * v / 2 - 0.5 * sum_sq * precision;
    grad.resize(x.size());
    grad(0) = -v / 9 - static_cast<double>(n) / 2 + 0.5 * sum_sq * precision;
    grad.tail(n) = (-rest * precision).matrix();
  };

  auto run_transitions = [&](const auto& logp_grad) {
    walnutpie::detail::Random<Scripted> rand(script);
    Eigen::VectorXd chol_mass = inv_mass.array().sqrt().inverse().matrix();
    Eigen::VectorXd grad;
    double logp;
    logp_grad(theta, logp, grad);
    RecordingAdapter adapter{
        walnutpie::detail::Adam(step, target_accept, learning_rate, gradient_decay,
                                sq_gradient_decay, stabilization, learning_rate_decay),
        adapt != 0,
        {}};
    for (std::size_t t = 0; t < num_transitions; ++t) {
      double step_used = adapt != 0 ? adapter.step_size() : step;
      adapter.alphas.clear();
      std::size_t depth;
      theta = walnutpie::detail::transition_w(
          rand, logp_grad, inv_mass, chol_mass, step_used, max_depth, max_step_halvings,
          min_micro_steps, max_error, std::move(theta), depth, grad, logp, adapter);
      std::printf("%zu %.17g %.17g %zu", depth, logp, step_used, adapter.alphas.size());
      for (double a : adapter.alphas) {
        std::printf(" %.17g", a);
      }
      print_vector(theta);
      std::printf("\n");
    }
  };

  auto run_warmup = [&](const auto& logp_grad) {
    using F = std::decay_t<decltype(logp_grad)>;
    Handler handler;
    // In warmup mode `inv_mass` holds the initial mass.
    walnutpie::InitChainConfig init(step, theta, inv_mass);
    auto warmup_cfg = walnutpie::WarmupConfigBuilder()
                          .mass_init_count(mass_init_count)
                          .max_macro_steps_target(max_macro_steps_target)
                          .step_accept_rate_target(target_accept)
                          .step_learning_rate(learning_rate)
                          .step_gradient_decay(gradient_decay)
                          .step_sq_gradient_decay(sq_gradient_decay)
                          .step_stabilization(stabilization)
                          .step_learn_rate_decay(learning_rate_decay)
                          .build();
    auto sampling_cfg = walnutpie::SamplingConfigBuilder()
                            .max_trajectory_doublings(max_depth)
                            .max_step_halvings(max_step_halvings)
                            .max_hamiltonian_error(max_error)
                            .min_micro_steps(min_micro_steps)
                            .build();
    walnutpie::AdaptiveWalnuts<F, Scripted, Handler> adaptive(script, handler, logp_grad, init,
                                                              warmup_cfg, sampling_cfg);
    for (std::size_t t = 0; t < num_transitions; ++t) {
      adaptive();
      std::printf("%.17g %zu %.17g", adaptive.step_size(), adaptive.min_micro_steps(),
                  handler.logp);
      print_vector(handler.inv_mass);
      print_vector(handler.theta);
      std::printf("\n");
    }
  };

  auto run = [&](const auto& logp_grad) {
    if (mode == "transition") {
      run_transitions(logp_grad);
    } else if (mode == "warmup") {
      run_warmup(logp_grad);
    } else {
      throw std::runtime_error("unknown mode " + mode);
    }
  };

  if (target == "gaussian") {
    run(gaussian);
  } else if (target == "funnel") {
    run(funnel);
  } else {
    throw std::runtime_error("unknown target " + target);
  }
  return 0;
}
