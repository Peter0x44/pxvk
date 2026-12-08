/* DllMain work of the game-folder proxies (dinput8.c, physxloader.c): load
 * pxvk's nvcuda.dll from the proxy's own folder, which installs pxvk's
 * redirects (src/runtime/loader.cpp) as pxvk-launch's injection does.
 * Neither sets a log: PXVK_LOG in a pxvk.ini or the environment does
 * (src/settings/settings.cpp). */
#ifndef PXVK_PROXY_ATTACH_H
#define PXVK_PROXY_ATTACH_H

#define WIN32_LEAN_AND_MEAN
#include <windows.h>

#include <wchar.h>

static void pxvk_proxy_attach(HINSTANCE instance)
{
    wchar_t path[MAX_PATH];
    wchar_t *slash;
    /* Already loaded (pxvk-launch, the other proxy, or a game that loads
     * nvcuda.dll by name from its folder): one pxvk per process. */
    if (GetModuleHandleW(L"nvcuda.dll") != NULL) return;
    if (GetModuleFileNameW(instance, path, MAX_PATH) == 0 || (slash = wcsrchr(path, L'\\')) == NULL) return;
    slash[1] = L'\0';
    if (wcslen(path) < MAX_PATH - 11) {
        wcscat(path, L"nvcuda.dll");
        LoadLibraryW(path);
    }
}

#endif
