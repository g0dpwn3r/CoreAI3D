vcpkg_from_github(
    OUT_SOURCE_PATH SOURCE_PATH
    REPO zlib-ng/minizip-ng
    REF 4.0.7
    SHA512 4d15d6b8a9c1c0f5d8f3a3c4c5e4f1d2a3b4c5d6e7f8a9b0c1d2e3f4a5b6c7d8
    HEAD_REF master
)

vcpkg_cmake_install(
    SOURCE_PATH ${SOURCE_PATH}
    OPTIONS
        -DMZ_BUILD_SHARED=OFF
        -DMZ_BUILD_TEST=OFF
        -DMZ_COMPAT=ON
        -DMZ_FETCH_LIBS=OFF
    CONFIG_ONLY
)

# Fix the -WError issue by patching CMakeLists.txt
vcpkg_replace_string(
    ${SOURCE_PATH}/CMakeLists.txt
    "-WError"
    "-Werror"
)
