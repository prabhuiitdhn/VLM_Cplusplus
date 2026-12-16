// httplib must be included before <windows.h>; this tiny header makes that explicit for files outside client/.
#pragma once
#ifdef _WIN32
#ifndef _WIN32_WINNT
#define _WIN32_WINNT 0x0A00
#endif
#endif
#include "httplib.h"
