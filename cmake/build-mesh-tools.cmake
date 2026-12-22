# xatlas (UV unwrapping, MIT) and meshoptimizer's simplifier (MIT), vendored
# under 3rd-party/ and built as their own static library with their own
# warnings off (this tree builds with -Werror). Used by stages/mesh/.
set(VPIPE_MESH_TOOLS_DIR ${CMAKE_SOURCE_DIR}/3rd-party)
add_library(vpipe_mesh_tools STATIC
    ${VPIPE_MESH_TOOLS_DIR}/xatlas/xatlas.cpp
    ${VPIPE_MESH_TOOLS_DIR}/meshoptimizer/simplifier.cpp
    ${VPIPE_MESH_TOOLS_DIR}/meshoptimizer/indexgenerator.cpp
    ${VPIPE_MESH_TOOLS_DIR}/meshoptimizer/allocator.cpp
)
target_include_directories(vpipe_mesh_tools SYSTEM PUBLIC
    ${VPIPE_MESH_TOOLS_DIR}/xatlas
    ${VPIPE_MESH_TOOLS_DIR}/meshoptimizer
)
target_compile_options(vpipe_mesh_tools PRIVATE -w -O3)
set_target_properties(vpipe_mesh_tools PROPERTIES
    POSITION_INDEPENDENT_CODE ON
    CXX_STANDARD 17
    CXX_VISIBILITY_PRESET hidden
)
