/* PhysXLoader.dll proxy: loads pxvk into a PhysX 2.x game without a
 * launcher and without taking dinput8.dll's name, which other mods use.
 *
 * The game's own PhysXLoader.dll is renamed to PhysXLoader_original.dll and
 * this one takes its place, next to pxvk's nvcuda.dll and pxvk-nvapi.dll.
 * PhysXLoader loads before PhysXCore and CUDART (often delay-loaded, at the
 * game's first PhysX call), so DllMain loading pxvk here is early enough.
 *
 * All exports are forwarders to PhysXLoader_original.dll
 * (physxloader.def). The ten names are the 2.8.4 loader's; 2.8.0 and 2.8.1
 * loaders lack NxCreateModule, which games built against them never ask
 * for, so one proxy serves every 2.8 loader. */
#include "attach.h"

BOOL WINAPI DllMain(HINSTANCE instance, DWORD reason, LPVOID reserved)
{
    (void)reserved;
    if (reason == DLL_PROCESS_ATTACH) {
        DisableThreadLibraryCalls(instance);
        pxvk_proxy_attach(instance);
    }
    return TRUE;
}
