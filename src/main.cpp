#include "uci.hpp"
#include <string>

int main(int argc, char* argv[]) {
    if (argc > 0) chess::UCIEngine::set_exe_dir(argv[0]);
    chess::UCIEngine engine;
    if (argc > 1 && std::string(argv[1]) == "bench") {
        std::string cmd = "bench";
        if (argc > 2) {
            cmd += " ";
            cmd += argv[2];
        }
        engine.handle_command(cmd);
        return 0;
    }
    engine.loop();
    return 0;
}
