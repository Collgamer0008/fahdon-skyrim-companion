cmake_minimum_required(VERSION 3.25)

project(Fahdon VERSION 0.5.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 23)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_INTERPROCEDURAL_OPTIMIZATION ON)
set(CMAKE_MSVC_RUNTIME_LIBRARY "MultiThreaded$<$<CONFIG:Debug>:Debug>DLL")

# CommonLibSSE-NG: one DLL for Skyrim SE, AE and GOG (addresses come from Address Library at runtime)
find_package(CommonLibSSE CONFIG REQUIRED)

# Dear ImGui v1.90.9 (MIT), vendored from github.com/ocornut/imgui (vcpkg's imgui port kept failing to
# extract on this machine: a locked temp folder, likely antivirus). Only the core and the DX11 backend.
set(IMGUI_DIR ${CMAKE_CURRENT_SOURCE_DIR}/external/imgui)
add_library(imgui STATIC
    ${IMGUI_DIR}/imgui.cpp ${IMGUI_DIR}/imgui_draw.cpp ${IMGUI_DIR}/imgui_tables.cpp
    ${IMGUI_DIR}/imgui_widgets.cpp ${IMGUI_DIR}/backends/imgui_impl_dx11.cpp)
target_include_directories(imgui PUBLIC ${IMGUI_DIR} ${IMGUI_DIR}/backends)
target_compile_definitions(imgui PUBLIC IMGUI_DISABLE_OBSOLETE_FUNCTIONS)

add_commonlibsse_plugin(${PROJECT_NAME}
    AUTHOR "Fahdon"
    SOURCES src/main.cpp src/Ipc.cpp src/Overlay.cpp src/Voice.cpp)

target_precompile_headers(${PROJECT_NAME} PRIVATE src/PCH.h)
# Ipc.cpp (WinHTTP), Overlay.cpp (D3D11/ImGui) and Voice.cpp (waveIn) need the real <windows.h>, which clashes
# with CommonLibSSE-NG's own Windows declarations: compile them without the CommonLib precompiled header.
set_source_files_properties(src/Ipc.cpp src/Overlay.cpp src/Voice.cpp PROPERTIES SKIP_PRECOMPILE_HEADERS ON)
target_link_libraries(${PROJECT_NAME} PRIVATE winhttp d3d11 dxgi winmm imgui)
target_compile_options(${PROJECT_NAME} PRIVATE /W4 /permissive- /utf-8)
