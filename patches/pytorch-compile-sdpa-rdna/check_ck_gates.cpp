#include <iostream>
#include <string>
#include <vector>

namespace {
constexpr char arch[] = "gfx1201:xnack-";
bool ck_compiled;
bool ck_arch_supported;
std::vector<std::string> warnings;

void record_warning(const char* message, const char* gpu_arch) {
  warnings.emplace_back(std::string(message) + gpu_arch);
}
} // namespace

namespace at {
enum class ROCmFABackend { Ck };

struct Context {
  static bool hasCKSDPA() {
    return ck_compiled;
  }

  static bool ckSDPASupported() {
    return ck_arch_supported;
  }

  ROCmFABackend getROCmFAPreferredBackend() const {
    return ROCmFABackend::Ck;
  }
};

Context globalContext() {
  return {};
}

namespace cuda {
struct DeviceProperties {
  const char* gcnArchName;
};

const DeviceProperties* getCurrentDeviceProperties() {
  static const DeviceProperties properties{arch};
  return &properties;
}
} // namespace cuda
} // namespace at

#define TORCH_WARN(...) record_warning(__VA_ARGS__)

bool check_flash(bool debug) {
#include "flash_ck.inc"
  return false;
}

bool check_efficient(bool debug) {
#include "efficient_ck.inc"
  return false;
}

#undef TORCH_WARN

int main() {
  struct Gate {
    const char* name;
    bool (*check)(bool);
  };
  const Gate gates[] = {
      {"Flash attention", check_flash},
      {"Mem efficient attention", check_efficient},
  };

  struct Case {
    bool compiled;
    bool arch_supported;
    bool expected;
  };
  const Case cases[] = {
      {false, false, false},
      {false, true, false},
      {true, false, false},
      {true, true, true},
  };

  bool passed = true;
  for (const auto& gate : gates) {
    for (const auto& test : cases) {
      for (bool debug : {false, true}) {
        ck_compiled = test.compiled;
        ck_arch_supported = test.arch_supported;
        warnings.clear();
        const bool actual = gate.check(debug);

        std::vector<std::string> expected_warnings;
        if (debug && !test.expected) {
          expected_warnings.emplace_back(
              std::string(gate.name) + " (CK) was not compiled for current AMD GPU architecture. "
              "Attempting to run on architecture " + arch);
        }

        const bool ok = actual == test.expected && warnings == expected_warnings;
        std::cout << std::boolalpha << (ok ? "PASS " : "FAIL ") << gate.name
                  << " CK compiled=" << test.compiled << " arch_supported=" << test.arch_supported
                  << " debug=" << debug << " returned=" << actual
                  << " warnings=" << warnings.size() << '\n';
        if (!ok) {
          std::cerr << "Expected return=" << test.expected
                    << " warnings=" << expected_warnings.size() << '\n';
          for (const auto& warning : warnings) {
            std::cerr << warning << '\n';
          }
        }
        passed &= ok;
      }
    }
  }
  return passed ? 0 : 1;
}
