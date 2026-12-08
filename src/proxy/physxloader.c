/* PhysXLoader.dll proxy: loads pxvk into a PhysX 2.x game without a
 * launcher (the drop-in in install.md).
 *
 * It replaces the game's own PhysXLoader.dll, next to pxvk's nvcuda.dll and
 * pxvk-nvapi.dll. PhysXLoader loads before PhysXCore and CUDART (often
 * delay-loaded, at the game's first PhysX call), so DllMain loading pxvk
 * here is early enough.
 *
 * Every PhysX call goes to the PhysX System Software's shared loader
 * (Common\PhysXLoader.dll, found through the registry), which pxvk needs
 * installed anyway. It picks the System Software core matching the SDK
 * version or update GUID the game passes, as the game's own loader does for
 * the games tried. The game's own loader is therefore not needed, and
 * nothing has to be renamed.
 *
 * The exports are thunks: the first call of each loads the shared loader
 * and looks the function up by name, later calls jump straight there.
 * Arguments and return values pass through untouched, so the functions'
 * signatures do not matter. The ten names are the 2.8.4 loaders'; 2.8.0 and
 * 2.8.1 loaders lack NxCreateModule, and games built against them never ask
 * for it. If the shared loader or a function is missing, the call returns
 * NULL, which PhysX games treat as "no PhysX".
 *
 * One exception: Batman: Arkham Origins (see "Arkham Origins' variant"
 * below), whose game, loader and engine use a different NxCreatePhysicsSDK
 * that the shared loader does not understand. For that call the proxy does
 * the work of the game's own loader itself. */
#define WIN32_LEAN_AND_MEAN
#include <windows.h>

#include <stdint.h>
#include <string.h>
#include <wchar.h>

#define LOADER_FUNCTIONS 10

static const char *const g_names[LOADER_FUNCTIONS] = {
    "NxCreateModule",        "NxCreatePhysicsSDK", "NxCreatePhysicsSDKWithID", "NxGetCookingLib",
    "NxGetCookingLibWithID", "NxGetFoundationSDK", "NxGetPhysicsSDK",          "NxGetPhysicsSDKAllocator",
    "NxGetUtilLib",          "NxReleasePhysicsSDK"};

/* Resolved targets, read by the thunks below. */
FARPROC pxvk_targets[LOADER_FUNCTIONS];

static HMODULE g_loader;

static void *missing(void) { return NULL; }

/* The System Software's Common\PhysXLoader.dll: "PhysXCore Path" names its
 * Engine folder, whose sibling is Common. Without the key, the default
 * install folder. */
static HMODULE load_system_loader(void)
{
    wchar_t path[MAX_PATH];
    DWORD size = sizeof(path);
    wchar_t *slash;
    if (RegGetValueW(HKEY_LOCAL_MACHINE, L"SOFTWARE\\AGEIA Technologies", L"PhysXCore Path", RRF_RT_REG_SZ, NULL,
                     path, &size) == ERROR_SUCCESS) {
        size_t length = wcslen(path);
        while (length > 0 && path[length - 1] == L'\\') path[--length] = L'\0';
        if ((slash = wcsrchr(path, L'\\')) != NULL && (size_t)(slash - path) < MAX_PATH - 25) {
            wcscpy(slash, L"\\Common\\PhysXLoader.dll");
            HMODULE module = LoadLibraryW(path);
            if (module != NULL) return module;
        }
    }
    const DWORD length = GetEnvironmentVariableW(L"ProgramFiles(x86)", path, MAX_PATH);
    if (length == 0 || length >= MAX_PATH - 48) {
        const DWORD fallback = GetEnvironmentVariableW(L"ProgramFiles", path, MAX_PATH);
        if (fallback == 0 || fallback >= MAX_PATH - 48) return NULL;
    }
    wcscat(path, L"\\NVIDIA Corporation\\PhysX\\Common\\PhysXLoader.dll");
    return LoadLibraryW(path);
}

/* Called by a thunk whose target is not resolved yet. */
__attribute__((used)) FARPROC __cdecl pxvk_resolve(int index)
{
    FARPROC target = NULL;
    if (g_loader == NULL) g_loader = load_system_loader();
    if (g_loader != NULL) target = GetProcAddress(g_loader, g_names[index]);
    if (target == NULL) target = (FARPROC)(void *)missing;
    pxvk_targets[index] = target;
    return target;
}

/* One thunk per export: jump to the resolved target, resolving it first if
 * needed. At a cdecl function's entry eax, ecx and edx hold nothing the
 * callee needs, so the resolver may use them. */
#define THUNK(name, index)                                                                                             \
    __asm__(".text\n"                                                                                                  \
            ".globl _" #name "\n"                                                                                      \
            "_" #name ":\n"                                                                                            \
            "    movl _pxvk_targets+4*" #index ", %eax\n"                                                              \
            "    testl %eax, %eax\n"                                                                                   \
            "    jz 1f\n"                                                                                              \
            "    jmp *%eax\n"                                                                                          \
            "1:  pushl $" #index "\n"                                                                                  \
            "    call _pxvk_resolve\n"                                                                                 \
            "    addl $4, %esp\n"                                                                                      \
            "    jmp *%eax\n")

/* Arkham Origins' variant.
 *
 * A PhysX 2 game has three parts: the game, the loader (PhysXLoader.dll),
 * which finds and starts the engine, and the engine (PhysXCore.dll), which
 * does the physics. Normally the game calls
 *
 *     NxCreatePhysicsSDK(version, allocator, output, desc, error, update_guid)
 *
 * and the loader asks the System Software for the engine registered under
 * update_guid, then calls the engine's 5-argument NpCreatePhysicsSDK. 2.8.0
 * and 2.8.1 games pass only the first five; the extra argument was added at
 * the end, so the shared loader serves them too.
 *
 * Arkham Origins (PhysX 2.8.4.9 with APEX 1.3) ships a game, loader and
 * engine that instead agree on
 *
 *     NxCreatePhysicsSDK(version, "BE9042F0-...", a3, a4, a5, error, update_guid)
 *
 * with a fixed module ID string inserted second, and an engine whose
 * NpCreatePhysicsSDK takes six arguments, that string among them. The shared
 * loader would read the string as an allocator, miss the update GUID, fall
 * back to the game folder's PhysXCore.dll and crash. So the proxy recognises
 * the string and does what the game's own loader does (read from its
 * disassembly):
 *
 *   1. Find the engine through the shared loader's NxCreateModule with the
 *      update GUID. This is the same lookup both loaders use (the System
 *      Software's PhysXUpdateLoader.dll); for Arkham Origins it gives the
 *      System Software's Engine\4F8D3BB436C7\PhysXCore.dll.
 *   2. Call that engine's NpCreatePhysicsSDK the six-argument way.
 *   3. Send the game's later calls for that SDK (NxGetPhysicsSDK and the
 *      others below) straight to the engine's matching Np functions, since
 *      the shared loader never saw this engine. The game's loader does the
 *      same: those exports only jump to the engine.
 *
 * Cooking is unaffected: both loaders find PhysXCooking with the same fixed
 * GUID, so NxGetCookingLib still goes to the shared loader. Arkham Origins
 * does not call NxCreatePhysicsSDKWithID. The System Software has one more
 * engine set up like Arkham Origins' (update GUID 844243E3-..., PhysXCore
 * 2.8.4.11), whose game, if any, presumably uses this variant too. */
static const char g_variant_id[] = "BE9042F0-ADC4-4b12-A93E-DB8A731FDBD5";

/* Error code PhysX reports when no engine is found (NXCE_PHYSX_NOT_FOUND),
 * stored first as the game's loader does. */
#define CREATE_ERROR_NOT_FOUND 1

/* PhysX SDK versions are 0xMMmmbb00; the error code is only written for SDKs
 * after 2.6.1, as in both loaders. */
#define VERSION_WITH_ERROR_CODE 0x2060100

typedef HMODULE(__cdecl *create_module_fn)(const char *name, const char *guid, unsigned version);
typedef void *(__cdecl *variant_create_fn)(unsigned version, const char *id, void *a3, void *a4, void *a5,
                                           int *error);
typedef int(__cdecl *release_fn)(void *sdk);

static HMODULE g_variant_core;

/* Points an export's thunk at a new target. */
static void set_target(const char *name, FARPROC target)
{
    for (int index = 0; index < LOADER_FUNCTIONS; index++)
        if (strcmp(g_names[index], name) == 0) pxvk_targets[index] = target;
}

static int __cdecl variant_release(void *sdk)
{
    const release_fn release = (release_fn)(void *)GetProcAddress(g_variant_core, "NpReleasePhysicsSDK");
    /* The engine stays loaded: the game's loader unloads it here, but games
     * release the SDK at exit, and keeping it is always safe. */
    return sdk != NULL && release != NULL ? release(sdk) : 0;
}

static void *variant_create(unsigned version, void *a3, void *a4, void *a5, int *error, const char *update_guid)
{
    static const char *const engine_functions[][2] = {
        {"NxGetFoundationSDK", "NpGetFoundationSDK"},
        {"NxGetPhysicsSDK", "NpGetPhysicsSDK"},
        {"NxGetPhysicsSDKAllocator", "NpGetPhysicsSDKAllocator"},
        {"NxGetUtilLib", "NpGetUtilLib"}};
    if (version <= VERSION_WITH_ERROR_CODE) error = NULL;
    if (error != NULL) *error = CREATE_ERROR_NOT_FOUND;

    /* 1. The engine, through the shared loader's lookup. */
    const create_module_fn create_module = (create_module_fn)(void *)pxvk_resolve(0);
    if (create_module == (create_module_fn)(void *)missing) return NULL;
    HMODULE core = create_module("PhysXCore", update_guid, version);
    if (core == NULL) return NULL;
    const variant_create_fn create = (variant_create_fn)(void *)GetProcAddress(core, "NpCreatePhysicsSDK");
    if (create == NULL) return NULL;

    /* 3. Later calls go to this engine. */
    g_variant_core = core;
    for (int i = 0; i < 4; i++) {
        const FARPROC target = GetProcAddress(core, engine_functions[i][1]);
        set_target(engine_functions[i][0], target != NULL ? target : (FARPROC)(void *)missing);
    }
    set_target("NxReleasePhysicsSDK", (FARPROC)(void *)variant_release);

    /* 2. The six-argument creation call. */
    int result = CREATE_ERROR_NOT_FOUND;
    void *sdk = create(version, g_variant_id, a3, a4, a5, &result);
    if (error != NULL) *error = result;
    return sdk;
}

typedef void *(__cdecl *create_sdk_fn)(void *, void *, void *, void *, void *, void *, void *);

/* NxCreatePhysicsSDK, the one export that looks at its arguments. A standard
 * caller passes an allocator pointer or NULL second, never this string. It
 * takes seven arguments, the most any caller passes; for callers passing
 * fewer, the extra ones are leftover values from the caller's stack, which
 * are copied as they are, so the shared loader sees exactly what the game
 * pushed. */
void *__cdecl NxCreatePhysicsSDK(void *a1, void *a2, void *a3, void *a4, void *a5, void *a6, void *a7)
{
    if (a2 != NULL && strcmp((const char *)a2, g_variant_id) == 0)
        return variant_create((unsigned)(uintptr_t)a1, a3, a4, a5, (int *)a6, (const char *)a7);
    const create_sdk_fn create = (create_sdk_fn)(void *)pxvk_resolve(1);
    return create(a1, a2, a3, a4, a5, a6, a7);
}

THUNK(NxCreateModule, 0);
THUNK(NxCreatePhysicsSDKWithID, 2);
THUNK(NxGetCookingLib, 3);
THUNK(NxGetCookingLibWithID, 4);
THUNK(NxGetFoundationSDK, 5);
THUNK(NxGetPhysicsSDK, 6);
THUNK(NxGetPhysicsSDKAllocator, 7);
THUNK(NxGetUtilLib, 8);
THUNK(NxReleasePhysicsSDK, 9);

/* Loads pxvk's nvcuda.dll from this DLL's own folder, which installs pxvk's
 * redirects (src/runtime/loader.cpp) as pxvk-launch's injection does. No
 * log is set here: PXVK_LOG in a pxvk.ini or the environment does
 * (src/settings/settings.cpp). */
static void load_pxvk(HINSTANCE instance)
{
    wchar_t path[MAX_PATH];
    wchar_t *slash;
    /* Already loaded (pxvk-launch, or a game that loads nvcuda.dll by name
     * from its folder): one pxvk per process. */
    if (GetModuleHandleW(L"nvcuda.dll") != NULL) return;
    if (GetModuleFileNameW(instance, path, MAX_PATH) == 0 || (slash = wcsrchr(path, L'\\')) == NULL) return;
    slash[1] = L'\0';
    if (wcslen(path) < MAX_PATH - 11) {
        wcscat(path, L"nvcuda.dll");
        LoadLibraryW(path);
    }
}

BOOL WINAPI DllMain(HINSTANCE instance, DWORD reason, LPVOID reserved)
{
    if (reason == DLL_PROCESS_ATTACH) {
        DisableThreadLibraryCalls(instance);
        load_pxvk(instance);
    } else if (reason == DLL_PROCESS_DETACH && reserved == NULL && g_loader != NULL) {
        FreeLibrary(g_loader);
    }
    return TRUE;
}
