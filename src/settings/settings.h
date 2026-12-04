// pxvk settings: environment variables and, in the runtime, pxvk.ini files.
//
// Every setting is named like its environment variable (docs/environment.md).
// The runtime (nvcuda.dll) also reads pxvk.ini next to itself (global) and
// next to the process's executable (per game); an environment variable
// overrides both, and the per-game file overrides the global one. The tools
// read environment variables only.
#pragma once

#include <string>
#include <vector>

namespace pxvk::settings {

// Runtime only, from DllMain before any lookup: reads the pxvk.ini files for
// `module`, the runtime's own HMODULE.
void load_files(void *module);

// The setting's value, or "" when unset. Values are in the ANSI code page,
// as GetEnvironmentVariableA returns them.
std::string get(const char *name);

// A switch: on when set to anything but empty, 0, off, false or no.
bool flag(const char *name);

// Lines for the log: the files read, problems in them, and every setting
// that is set, with its source.
std::vector<std::string> report();

} // namespace pxvk::settings
