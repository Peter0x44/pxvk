// pxvk settings: environment variables and pxvk.ini files (settings.h).
#include "settings.h"

#include <windows.h>

#include <cstring>
#include <iterator>
#include <map>

namespace pxvk::settings {
namespace {

// Settings a pxvk.ini may contain: the runtime's own variables
// (docs/environment.md). The harness, frame logger and tracer variables, and
// PXVK_FRAME, which the harness sets, are not settings of the runtime.
constexpr const char *kFileSettings[] = {
    "PXVK_LOG", "PXVK_DEVICE", "PXVK_NVAPI", "PXVK_CHILDREN", "PXVK_CACHE_DIR", "PXVK_API_LOG",
    "PXVK_PROFILE", "PXVK_SYNC", "PXVK_DUMP_SPIRV", "PXVK_NO_FTZ_EMULATION", "PXVK_NO_FLOAT_ATOMICS",
    "PXVK_NO_MAXIMAL_RECONVERGENCE", "PXVK_SUBGROUP_SIZE", "PXVK_SM_COUNT", "PXVK_MAX_SHARED",
    "PXVK_PIPELINE_STATS", "PXVK_VALIDATION", "PXVK_HEAP_MEMORY", "PXVK_CAPTURE_DIR", "PXVK_CAPTURE_KERNEL",
    "PXVK_CAPTURE_LAUNCHES", "PXVK_CAPTURE_FRAMES", "PXVK_CAPTURE_COUNT"};

// Settings that name a file or folder: relative values in a pxvk.ini are
// relative to the folder of that pxvk.ini.
constexpr const char *kPathSettings[] = {"PXVK_LOG", "PXVK_CACHE_DIR", "PXVK_DUMP_SPIRV", "PXVK_CAPTURE_DIR"};

bool listed(const char *const *list, std::size_t count, const std::string &name)
{
    for (std::size_t i = 0; i < count; ++i)
        if (name == list[i]) return true;
    return false;
}

struct Source {
    std::string label; // for the log: the file, or how the default arose
    std::map<std::string, std::string> values;
};

struct Store {
    // Lowest priority first: the default, the global file, the game's file.
    // Environment variables override all of them.
    std::vector<Source> sources;
    std::vector<std::string> notes;
};

Store &store()
{
    static Store s;
    return s;
}

std::string environment(const char *name)
{
    char value[1024];
    const DWORD length = GetEnvironmentVariableA(name, value, sizeof(value));
    return length && length < sizeof(value) ? std::string(value, length) : std::string();
}

std::wstring folder_of(const std::wstring &path)
{
    const std::size_t slash = path.find_last_of(L"\\/");
    return slash == std::wstring::npos ? std::wstring() : path.substr(0, slash + 1);
}

std::wstring module_path(HMODULE module)
{
    wchar_t path[MAX_PATH];
    const DWORD length = GetModuleFileNameW(module, path, MAX_PATH);
    return length && length < MAX_PATH ? std::wstring(path, length) : std::wstring();
}

std::string to_ansi(const std::wstring &text)
{
    if (text.empty()) return {};
    const int bytes = WideCharToMultiByte(CP_ACP, 0, text.data(), static_cast<int>(text.size()), nullptr, 0,
                                          nullptr, nullptr);
    std::string out(static_cast<std::size_t>(bytes), '\0');
    WideCharToMultiByte(CP_ACP, 0, text.data(), static_cast<int>(text.size()), &out[0], bytes, nullptr, nullptr);
    return out;
}

std::wstring from_utf8(const std::string &text)
{
    if (text.empty()) return {};
    const int chars = MultiByteToWideChar(CP_UTF8, 0, text.data(), static_cast<int>(text.size()), nullptr, 0);
    std::wstring out(static_cast<std::size_t>(chars), L'\0');
    MultiByteToWideChar(CP_UTF8, 0, text.data(), static_cast<int>(text.size()), &out[0], chars);
    return out;
}

std::string trim(const std::string &text)
{
    const std::size_t begin = text.find_first_not_of(" \t\r\n");
    if (begin == std::string::npos) return {};
    return text.substr(begin, text.find_last_not_of(" \t\r\n") - begin + 1);
}

bool absolute(const std::wstring &path)
{
    return (path.size() >= 2 && path[1] == L':') || (!path.empty() && (path[0] == L'\\' || path[0] == L'/'));
}

// Reads one pxvk.ini (UTF-8, optional BOM). Returns false if there is none.
bool read_file(const std::wstring &path, Source &source, std::vector<std::string> &notes)
{
    HANDLE file = CreateFileW(path.c_str(), GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_WRITE, nullptr, OPEN_EXISTING,
                              FILE_ATTRIBUTE_NORMAL, nullptr);
    if (file == INVALID_HANDLE_VALUE) return false;
    std::string text;
    char buffer[4096];
    DWORD got = 0;
    while (text.size() < (1u << 20) && ReadFile(file, buffer, sizeof(buffer), &got, nullptr) && got)
        text.append(buffer, got);
    CloseHandle(file);
    if (text.compare(0, 3, "\xEF\xBB\xBF") == 0) text.erase(0, 3);

    const std::string label = to_ansi(path);
    source.label = label;
    const std::wstring folder = folder_of(path);
    std::size_t start = 0;
    for (int line_number = 1; start <= text.size(); ++line_number) {
        std::size_t end = text.find('\n', start);
        if (end == std::string::npos) end = text.size();
        std::string line = trim(text.substr(start, end - start));
        start = end + 1;
        if (line.empty() || line[0] == ';' || line[0] == '#') continue;
        const std::size_t equals = line.find('=');
        if (line[0] == '[') {
            notes.push_back(label + " line " + std::to_string(line_number) +
                            ": sections are not supported; the settings after it apply too");
            continue;
        }
        if (equals == std::string::npos) {
            notes.push_back(label + " line " + std::to_string(line_number) + ": ignored, not NAME = value");
            continue;
        }
        const std::string name = trim(line.substr(0, equals));
        std::string value = trim(line.substr(equals + 1));
        if (!value.empty() && (value[0] == '"' || value[0] == '\'')) {
            // Quoted: up to the closing quote; anything after it is ignored.
            const std::size_t close = value.find(value[0], 1);
            value = value.substr(1, close == std::string::npos ? std::string::npos : close - 1);
        } else {
            // A comment may follow the value after whitespace.
            for (std::size_t i = 1; i < value.size(); ++i)
                if ((value[i] == ';' || value[i] == '#') && (value[i - 1] == ' ' || value[i - 1] == '\t')) {
                    value = trim(value.substr(0, i));
                    break;
                }
        }
        if (!listed(kFileSettings, std::size(kFileSettings), name)) {
            notes.push_back(label + " line " + std::to_string(line_number) + ": unknown setting " + name);
            continue;
        }
        std::wstring wide = from_utf8(value);
        if (listed(kPathSettings, std::size(kPathSettings), name) && !wide.empty() && !absolute(wide) &&
            !(name == "PXVK_CACHE_DIR" && _wcsicmp(wide.c_str(), L"off") == 0))
            wide = folder + wide;
        source.values[name] = to_ansi(wide);
    }
    return true;
}

} // namespace

void load_files(void *module)
{
    Store &s = store();
    const std::wstring own_folder = folder_of(module_path(static_cast<HMODULE>(module)));
    const std::wstring game_folder = folder_of(module_path(nullptr));

    // Started through the dinput8.dll proxy in the game folder: log there by
    // default (docs/install.md), lower than any pxvk.ini or environment value.
    Source fallback;
    fallback.label = "default (dinput8.dll beside nvcuda.dll)";
    if (!own_folder.empty() && GetModuleHandleW((own_folder + L"dinput8.dll").c_str()) != nullptr)
        fallback.values["PXVK_LOG"] = to_ansi(own_folder + L"pxvk.log");
    s.sources.push_back(fallback);

    // The global file, then the game's; one file when both are the same
    // folder (the drop-in install).
    std::vector<std::wstring> folders = {own_folder};
    if (_wcsicmp(game_folder.c_str(), own_folder.c_str()) != 0) folders.push_back(game_folder);
    for (const std::wstring &folder : folders) {
        if (folder.empty()) continue;
        Source source;
        if (read_file(folder + L"pxvk.ini", source, s.notes)) s.sources.push_back(source);
    }
}

std::string get(const char *name)
{
    std::string value = environment(name);
    if (!value.empty()) return value;
    const Store &s = store();
    for (auto source = s.sources.rbegin(); source != s.sources.rend(); ++source) {
        const auto found = source->values.find(name);
        if (found != source->values.end()) return found->second;
    }
    return {};
}

bool flag(const char *name)
{
    const std::string value = get(name);
    for (const char *off : {"", "0", "off", "false", "no"})
        if (_stricmp(value.c_str(), off) == 0) return false;
    return true;
}

std::vector<std::string> report()
{
    const Store &s = store();
    std::vector<std::string> lines;
    for (const Source &source : s.sources)
        if (source.label.find("default") != 0) lines.push_back("settings file " + source.label);
    lines.insert(lines.end(), s.notes.begin(), s.notes.end());
    for (const char *name : kFileSettings) {
        std::string value = environment(name), from = "environment";
        if (value.empty())
            for (auto source = s.sources.rbegin(); source != s.sources.rend(); ++source) {
                const auto found = source->values.find(name);
                if (found != source->values.end()) {
                    value = found->second;
                    from = source->label;
                    break;
                }
            }
        if (!value.empty()) lines.push_back(std::string("setting ") + name + "=" + value + " (" + from + ")");
    }
    return lines;
}

} // namespace pxvk::settings
