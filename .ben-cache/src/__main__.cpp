#include "ben_common.hpp"

int main(int argc, char** argv) {
  ben::g_argc = argc;
  ben::g_argv = argv;
  ben::install_crash_handler();
  BEN_TRACE_FN("<main>", "src/main.ben", 1);
  BEN_TRACE_LINE(648);
  auto res = run_microgpt();
  BEN_TRACE_LINE(649);
  if ((!static_cast<bool>(res))) {
    ben::print((ben::String("error: ") + ben::to_str(ben::RsValue::field_or_error(res))));
    exit(static_cast<int64_t>(1LL));
  }
  BEN_TRACE_LINE(652);
  exit(static_cast<int64_t>(0LL));
  return 0;
}
