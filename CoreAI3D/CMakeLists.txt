cmake_minimum_required(VERSION 3.16)
project(CoreAI3D)


# Zorg dat protoc beide dirs kan zien
set(PROTOBUF_IMPORT_DIRS
    ${CMAKE_CURRENT_SOURCE_DIR}
)

# If local google/googleapis directories exist inside this subproject, add them to import dirs
set(LOCAL_GOOGLE_DIR "${CMAKE_CURRENT_SOURCE_DIR}/google")
set(LOCAL_GOOGLEAPIS_DIR "${CMAKE_CURRENT_SOURCE_DIR}/googleapis")
if(EXISTS "${LOCAL_GOOGLE_DIR}")
    list(APPEND PROTOBUF_IMPORT_DIRS "${LOCAL_GOOGLE_DIR}")
    message(STATUS "Adding local google proto dir to import dirs: ${LOCAL_GOOGLE_DIR}")
    if(NOT EXISTS "${CMAKE_CURRENT_BINARY_DIR}/google")
        file(COPY "${LOCAL_GOOGLE_DIR}" DESTINATION "${CMAKE_CURRENT_BINARY_DIR}")
        message(STATUS "Copied local googleapis to build dir: ${CMAKE_CURRENT_BINARY_DIR}/google")
    else()
        message(STATUS "Build dir already contains googleapis: ${CMAKE_CURRENT_BINARY_DIR}/googleapis")
    endif()
endif()
if(EXISTS "${LOCAL_GOOGLEAPIS_DIR}")
    list(APPEND PROTOBUF_IMPORT_DIRS "${LOCAL_GOOGLEAPIS_DIR}")
    message(STATUS "Adding local googleapis proto dir to import dirs: ${LOCAL_GOOGLEAPIS_DIR}")
    # Copy local googleapis into the binary dir at configure time so protoc can find imports during code generation
    if(NOT EXISTS "${CMAKE_CURRENT_BINARY_DIR}/googleapis")
        file(COPY "${LOCAL_GOOGLEAPIS_DIR}" DESTINATION "${CMAKE_CURRENT_BINARY_DIR}")
        message(STATUS "Copied local googleapis to build dir: ${CMAKE_CURRENT_BINARY_DIR}/googleapis")
    else()
        message(STATUS "Build dir already contains googleapis: ${CMAKE_CURRENT_BINARY_DIR}/googleapis")
    endif()
endif()

# Set Boost policy to avoid version mismatch warnings
if(POLICY CMP0167)
    cmake_policy(SET CMP0167 NEW)
endif()

# --- Find and Link Boost Components ---
# With vcpkg, Boost is provided via CMake config packages. The component targets
# (Boost::program_options, Boost::filesystem, ...) are only defined when the
# components are explicitly requested through find_package COMPONENTS.
if(POLICY CMP0167)
    cmake_policy(SET CMP0167 NEW)
endif()

# Request the Boost components this project links against so the imported
# Boost::* targets are defined.
find_package(Boost CONFIG REQUIRED COMPONENTS
    program_options
    filesystem
    system
    regex
)

if(Boost_FOUND)
    message(STATUS "Found Boost include dirs: ${Boost_INCLUDE_DIRS}")
    message(STATUS "Found Boost libraries: ${Boost_LIBRARIES}")
endif()

find_package(absl CONFIG REQUIRED)
# pkg_check_modules(UTF8_RANGE utf8_range)
find_package(ZLIB REQUIRED)
find_package(CURL REQUIRED)
find_package(zstd CONFIG REQUIRED)
find_package(lz4 CONFIG REQUIRED)
find_package(nlohmann_json CONFIG REQUIRED)

find_package(gRPC REQUIRED)
find_package(Protobuf REQUIRED)

# Prefer Protobuf include dir provided by the CMake package
if(NOT DEFINED PROTOBUF_INCLUDE_DIR OR NOT PROTOBUF_INCLUDE_DIR)
    if(DEFINED Protobuf_INCLUDE_DIR)
        set(PROTOBUF_INCLUDE_DIR ${Protobuf_INCLUDE_DIR})
    elseif(DEFINED Protobuf_INCLUDE_DIRS)
        # take first entry
        list(GET Protobuf_INCLUDE_DIRS 0 _first_proto_include)
        set(PROTOBUF_INCLUDE_DIR ${_first_proto_include})
    elseif(TARGET protobuf::libprotobuf)
        # extract include dirs from the imported target
        get_target_property(_pb_includes protobuf::libprotobuf INTERFACE_INCLUDE_DIRECTORIES)
        if(_pb_includes)
            list(GET _pb_includes 0 _first_proto_include)
            set(PROTOBUF_INCLUDE_DIR ${_first_proto_include})
        endif()
    endif()
endif()


if(PROTOBUF_INCLUDE_DIR)
    message(STATUS "Found protobuf include dir: ${PROTOBUF_INCLUDE_DIR}")
    list(APPEND PROTOBUF_IMPORT_DIRS ${PROTOBUF_INCLUDE_DIR})
    list(APPEND PROTOBUF_IMPORT_DIRS ${PROTOBUF_INCLUDE_DIR}/google ${PROTOBUF_INCLUDE_DIR}/googleapis)
else()
    message(WARNING "Could not find protobuf include directory; proto import may fail if google/googleapis are not available. Install protobuf via system package manager.")
endif()

# Find google-cloud-cpp include dirs
if(TARGET google-cloud-cpp::speech)
    get_target_property(GOOGLE_CLOUD_CPP_INCLUDE_DIRS google-cloud-cpp::speech INTERFACE_INCLUDE_DIRECTORIES)
    if(GOOGLE_CLOUD_CPP_INCLUDE_DIRS)
        message(STATUS "Found google-cloud-cpp include dirs: ${GOOGLE_CLOUD_CPP_INCLUDE_DIRS}")
        list(APPEND IMPORT_DIRS_FOR_PROTO ${GOOGLE_CLOUD_CPP_INCLUDE_DIRS})
    endif()
endif()

# Build explicit import dirs list with preferred order (system googleapis first)
set(IMPORT_DIRS_FOR_PROTO "")
# prefer system googleapis then local googleapis, then local google, then protobuf include dir, then project root
if(PROTOBUF_INCLUDE_DIR)
    list(APPEND IMPORT_DIRS_FOR_PROTO "${PROTOBUF_INCLUDE_DIR}/googleapis")
    list(APPEND IMPORT_DIRS_FOR_PROTO "${PROTOBUF_INCLUDE_DIR}/google")
endif()
if(EXISTS "${LOCAL_GOOGLEAPIS_DIR}")
    list(APPEND IMPORT_DIRS_FOR_PROTO "${LOCAL_GOOGLEAPIS_DIR}")
    # also prefer the copied binary location if present
    list(APPEND IMPORT_DIRS_FOR_PROTO "${CMAKE_CURRENT_BINARY_DIR}/googleapis")
endif()
if(EXISTS "${LOCAL_GOOGLE_DIR}")
    list(APPEND IMPORT_DIRS_FOR_PROTO "${LOCAL_GOOGLE_DIR}")
    list(APPEND IMPORT_DIRS_FOR_PROTO "${CMAKE_CURRENT_BINARY_DIR}/google")
endif()
list(APPEND IMPORT_DIRS_FOR_PROTO "${CMAKE_CURRENT_SOURCE_DIR}")

# Remove any import dirs that do not exist
set(VALID_PROTOBUF_IMPORT_DIRS "")
foreach(_dir IN LISTS IMPORT_DIRS_FOR_PROTO)
    if(_dir AND EXISTS "${_dir}")
        list(APPEND VALID_PROTOBUF_IMPORT_DIRS "${_dir}")
    else()
        message(VERBOSE "Skipping non-existing proto import dir: ${_dir}")
    endif()
endforeach()

message(STATUS "Final protobuf import dirs: ${VALID_PROTOBUF_IMPORT_DIRS}")

# Check proto source exists
set(CLOUD_SPEECH_PROTO "${CMAKE_CURRENT_SOURCE_DIR}/cloud_speech.proto")
if(NOT EXISTS "${CLOUD_SPEECH_PROTO}")
    message(FATAL_ERROR "Missing proto file: ${CLOUD_SPEECH_PROTO}. Ensure cloud_speech.proto is present in ${CMAKE_CURRENT_SOURCE_DIR}.")
endif()

# --- Define Executable and Link Libraries ---

# Note: cloud_speech.proto imports google/cloud/speech/v1/resource.proto and google/rpc/status.proto.
# google-cloud-cpp provides pre-generated protobuf headers and libraries that include all these types.
# Instead of generating our own protos (which would conflict with the pre-built ones), we use the
# ones from vcpkg's google-cloud-cpp package.

# Find and link against google-cloud-cpp speech protos library
# VCPKG_TARGET_TRIPLET is set by vcpkg toolchain, default to common values if not set
if(NOT DEFINED VCPKG_TARGET_TRIPLET)
    set(VCPKG_TARGET_TRIPLET "x64-linux")
endif()

# Determine the correct library path based on build type (use generator expression for multi-config)
set(_speech_protos_lib_dir "${CMAKE_CURRENT_SOURCE_DIR}/../vcpkg_installed/${VCPKG_TARGET_TRIPLET}")

find_library(GOOGLE_CLOUD_SPEECH_PROTOS_LIB
    NAMES google_cloud_cpp_speech_protos
    PATHS "${_speech_protos_lib_dir}"
    PATH_SUFFIXES lib debug/lib
)

# Find rpc_status_protos for google.rpc.Status symbols
find_library(GOOGLE_CLOUD_RPC_STATUS_PROTOS_LIB
    NAMES google_cloud_cpp_rpc_status_protos
    PATHS "${_speech_protos_lib_dir}"
    PATH_SUFFIXES lib debug/lib
)

if(GOOGLE_CLOUD_SPEECH_PROTOS_LIB)
    message(STATUS "Found google-cloud-cpp speech protos library: ${GOOGLE_CLOUD_SPEECH_PROTOS_LIB}")
    if(GOOGLE_CLOUD_RPC_STATUS_PROTOS_LIB)
        message(STATUS "Found google-cloud-cpp rpc_status protos library: ${GOOGLE_CLOUD_RPC_STATUS_PROTOS_LIB}")
    endif()
    
    # Create an interface library to provide include paths and link deps
    add_library(proto_objs INTERFACE)
    # Add include directories for the protobuf headers from vcpkg
    target_include_directories(proto_objs INTERFACE
        ${PROTOBUF_INCLUDE_DIR}
        "${_speech_protos_lib_dir}/include"
    )
    target_link_libraries(proto_objs INTERFACE ${GOOGLE_CLOUD_SPEECH_PROTOS_LIB})
    if(GOOGLE_CLOUD_RPC_STATUS_PROTOS_LIB)
        target_link_libraries(proto_objs INTERFACE ${GOOGLE_CLOUD_RPC_STATUS_PROTOS_LIB})
    endif()
else()
    message(WARNING "google-cloud-cpp speech protos library not found - falling back to generating protos")
    # Fallback to generating protos ourselves
    protobuf_generate_cpp(PROTO_SRCS PROTO_HDRS
        ${CLOUD_SPEECH_PROTO}
        IMPORT_DIRS ${VALID_PROTOBUF_IMPORT_DIRS}
    )
    add_library(proto_objs ${PROTO_SRCS} ${PROTO_HDRS})
endif()

set(SOURCE_FILES
    main.cpp
    src/Core.cpp
    src/Train.cpp
    src/Predict.cpp
    src/Language.cpp
    src/APIServer.cpp
    src/AuthTables.cpp
    src/AudioModule.cpp
    src/MathModule.cpp
    src/SystemModule.cpp
    src/WebModule.cpp
    src/ModuleOrchestrator.cpp
    src/WebSocketServer.cpp
    src/VisionModule.cpp
    src/Gemini.cpp
    src/Optimizer.cpp
    src/LearningRateScheduler.cpp
    src/DataAugmentation.cpp
    src/ValidationFramework.cpp
    src/BenchmarkingEngine.cpp
    # src/HyperparameterTuner.cpp
)

# Add USE_MYSQL preprocessor definition conditionally (default ON for database functionality)
# NOTE: must be declared before the first use of USE_MYSQL below, otherwise
# Database.cpp would not be compiled while the USE_MYSQL macro is still defined,
# producing undefined-reference link errors for Database::* symbols.
option(USE_MYSQL "Enable MySQL support" ON)

if(USE_MYSQL)
    list(APPEND SOURCE_FILES src/Database.cpp)
endif()

# Add Linux-specific modules only on Linux
if(NOT WIN32)
    list(APPEND SOURCE_FILES src/LinuxModule.cpp)
endif()

# Create library source files (exclude main.cpp)
set(LIB_SOURCE_FILES ${SOURCE_FILES})
list(REMOVE_ITEM LIB_SOURCE_FILES main.cpp)

# Create CoreAI3DLib library
add_library(CoreAI3DLib ${LIB_SOURCE_FILES})

# Set include directories for CoreAI3DLib
target_include_directories(CoreAI3DLib PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}/include
    ${CMAKE_CURRENT_BINARY_DIR}
)

# Add the PCH configuration to your library target
target_precompile_headers(CoreAI3DLib
    # Use the public keyword so all dependent executables (like CoreAI3D) also use the PCH
    PUBLIC
        <iostream> # Example: You can list common system headers directly
        <string>
        # Reference the header file you created
        ${CMAKE_CURRENT_SOURCE_DIR}/include/CoreAI3D_pch.hpp
)

find_path(MYSQL_INCLUDE_DIR 
    NAMES mysqlx/xdevapi.h 
    PATHS "${CMAKE_CURRENT_SOURCE_DIR}/../vcpkg_installed/${VCPKG_TARGET_TRIPLET}/include"
)
if(USE_MYSQL)
    # First, try to find system MySQL Connector/C++ shared library via pkg-config.
    # The shared library includes all template instantiations (e.g. Value::get<long long>())
    # that the static build is missing.
    pkg_check_modules(MYSQLCPP system IMPORTED_TARGET libmysqlcppconn8)
    if(MYSQLCPP_FOUND)
        message(STATUS "Found system MySQL Connector/C++ shared library: ${MYSQLCPP_LIBRARIES}")
        target_link_libraries(CoreAI3DLib PUBLIC PkgConfig::MYSQLCPP)
        if(MYSQL_INCLUDE_DIR)
            target_include_directories(CoreAI3DLib PUBLIC ${MYSQL_INCLUDE_DIR})
        endif()
    else()
        message(STATUS "System MySQL Connector/C++ not found via pkg-config, trying vcpkg CMake config")
        # Try to find mysql-connector-cpp via CMake config first (preferred).
        # vcpkg's port exports either unofficial::mysql-connector-cpp::connector
        # (package unofficial-mysql-connector-cpp) or the mysql::concpp alias
        # (package mysql-concpp). Fall back to manual library lookup if neither
        # config is present in the installed tree.
        find_package(unofficial-mysql-connector-cpp CONFIG QUIET)
        if(NOT unofficial-mysql-connector-cpp_FOUND)
            find_package(mysql-concpp CONFIG QUIET)
        endif()

        if(unofficial-mysql-connector-cpp_FOUND)
            message(STATUS "Found mysql-connector-cpp via vcpkg CMake config")
            if(TARGET unofficial::mysql-connector-cpp::connector)
                target_link_libraries(CoreAI3DLib PUBLIC unofficial::mysql-connector-cpp::connector)
            elseif(TARGET unofficial::mysql-connector-cpp::connector-jdbc)
                target_link_libraries(CoreAI3DLib PUBLIC unofficial::mysql-connector-cpp::connector-jdbc)
            endif()
        elseif(mysql-concpp_FOUND)
            message(STATUS "Found mysql-connector-cpp via mysql-concpp CMake config")
            if(TARGET mysql::concpp8)
                target_link_libraries(CoreAI3DLib PUBLIC mysql::concpp8)
            elseif(TARGET mysql::concpp8-static)
                target_link_libraries(CoreAI3DLib PUBLIC mysql::concpp8-static)
            elseif(TARGET mysql::concpp)
                target_link_libraries(CoreAI3DLib PUBLIC mysql::concpp)
            elseif(TARGET mysql::concpp-static)
                target_link_libraries(CoreAI3DLib PUBLIC mysql::concpp-static)
            endif()
        else()
            message(STATUS "mysql-connector-cpp CMake config not found, using manual find_library")
            # vcpkg's static build installs two archives:
            #   libmysqlcppconn8x.a  -> X DevAPI implementation used by mysqlx/xdevapi.h
            #   libmysqlcppconn8.a   -> bundled MySQL client library
            # Both must be linked, with the X DevAPI library first.
            set(_mysql_concpp_root "${CMAKE_CURRENT_SOURCE_DIR}/../vcpkg_installed/${VCPKG_TARGET_TRIPLET}")

            find_library(MYSQL_CONCPP_X_LIB
                NAMES mysqlcppconn8x mysqlcppconnx mysqlcppconnx-static
                PATHS "${_mysql_concpp_root}"
                PATH_SUFFIXES lib debug/lib
                NO_DEFAULT_PATH
            )
            if(NOT MYSQL_CONCPP_X_LIB)
                find_library(MYSQL_CONCPP_X_LIB
                    NAMES mysqlcppconn8x mysqlcppconnx mysqlcppconnx-static
                )
            endif()

            find_library(MYSQL_CONCPP_CLIENT_LIB
                NAMES mysqlcppconn8 mysqlcppconn mysqlcppconn-static
                PATHS "${_mysql_concpp_root}"
                PATH_SUFFIXES lib debug/lib
                NO_DEFAULT_PATH
            )
            if(NOT MYSQL_CONCPP_CLIENT_LIB)
                find_library(MYSQL_CONCPP_CLIENT_LIB
                    NAMES mysqlcppconn8 mysqlcppconn mysqlcppconn-static
                )
            endif()

            if(NOT MYSQL_CONCPP_X_LIB)
                message(FATAL_ERROR "Could not find MySQL Connector/C++ X DevAPI library (looked for mysqlcppconn8x / mysqlcppconnx)")
            endif()
            if(NOT MYSQL_CONCPP_CLIENT_LIB)
                message(FATAL_ERROR "Could not find MySQL Connector/C++ client library (looked for mysqlcppconn8 / mysqlcppconn)")
            endif()

            message(STATUS "Found MySQL Connector/C++ X DevAPI library: ${MYSQL_CONCPP_X_LIB}")
            message(STATUS "Found MySQL Connector/C++ client library: ${MYSQL_CONCPP_CLIENT_LIB}")
            target_link_libraries(CoreAI3DLib PUBLIC ${MYSQL_CONCPP_X_LIB} ${MYSQL_CONCPP_CLIENT_LIB})
            if(MYSQL_INCLUDE_DIR)
                target_include_directories(CoreAI3DLib PUBLIC ${MYSQL_INCLUDE_DIR})
            endif()

            # Static mysql-connector-cpp needs these transitive dependencies.
            find_package(Threads REQUIRED)
            find_package(RapidJSON CONFIG REQUIRED)
            target_link_libraries(CoreAI3DLib PUBLIC
                Threads::Threads
                rapidjson
                ${CMAKE_DL_LIBS}
            )
        endif()
    endif()

    target_compile_definitions(CoreAI3DLib PUBLIC USE_MYSQL)

    find_package(OpenSSL REQUIRED)
    target_link_libraries(CoreAI3DLib PUBLIC OpenSSL::SSL OpenSSL::Crypto)

    find_package(ZLIB REQUIRED)
    target_link_libraries(CoreAI3DLib PUBLIC ZLIB::ZLIB)
else()
    message(STATUS "MySQL support disabled")
endif()
if(ABSL_FOUND)
    target_include_directories(CoreAI3DLib PUBLIC ${ABSL_INCLUDE_DIRS})
endif()
if(UTF8_RANGE_FOUND)
    target_include_directories(CoreAI3DLib PUBLIC ${UTF8_RANGE_INCLUDE_DIRS})
endif()
if(ZSTD_FOUND)
    target_include_directories(CoreAI3DLib PUBLIC ${ZSTD_INCLUDE_DIRS})
endif()
if(NLOHMANN_JSON_FOUND)
    target_include_directories(CoreAI3DLib PUBLIC ${NLOHMANN_JSON_INCLUDE_DIRS})
endif()
if(GOOGLE_CLOUD_CPP_SPEECH_FOUND)
    target_include_directories(CoreAI3DLib PUBLIC ${GOOGLE_CLOUD_CPP_SPEECH_INCLUDE_DIRS})
endif()
if(GOOGLE_CLOUD_CPP_COMMON_FOUND)
    target_include_directories(CoreAI3DLib PUBLIC ${GOOGLE_CLOUD_CPP_COMMON_INCLUDE_DIRS})
endif()
if(LZ4_FOUND)
    target_include_directories(CoreAI3DLib PUBLIC ${LZ4_INCLUDE_DIRS})
endif()

# Link libraries to CoreAI3DLib
target_link_libraries(CoreAI3DLib PUBLIC
    proto_objs
    Boost::program_options
    Boost::filesystem
    Boost::system
    Boost::regex
    absl::absl_check
    absl::absl_log
    absl::algorithm
    absl::base
    absl::bind_front
    absl::bits
    absl::btree
    absl::cleanup
    absl::cord
    absl::core_headers
    absl::debugging
    absl::die_if_null
    absl::dynamic_annotations
    absl::flags
    absl::flat_hash_map
    absl::flat_hash_set
    absl::function_ref
    absl::hash
    absl::layout
    absl::log_initialize
    absl::log_globals
    absl::log_severity
    absl::log_internal_message
    absl::log_internal_check_op
    absl::memory
    absl::node_hash_map
    absl::node_hash_set
    absl::random_distributions
    absl::random_random
    absl::span
    absl::status
    absl::statusor
    absl::strings
    absl::synchronization
    absl::time
    absl::type_traits
    absl::utility
    $<$<TARGET_EXISTS:utf8_range::utf8_validity>:utf8_range::utf8_validity>
    $<$<TARGET_EXISTS:utf8_range::utf8_range>:utf8_range::utf8_range>
    ZLIB::ZLIB
    CURL::libcurl
    gRPC::grpc++
    zstd::libzstd
    protobuf::libprotoc
    protobuf::libprotobuf
    protobuf::libprotobuf-lite
    nlohmann_json::nlohmann_json
    $<$<TARGET_EXISTS:google-cloud-cpp::speech>:google-cloud-cpp::speech>
    $<$<TARGET_EXISTS:google-cloud-cpp::common>:google-cloud-cpp::common>
    resolv
    lz4::lz4
)

add_executable(CoreAI3D main.cpp)

# Disable LTO for now to avoid protobuf symbol conflicts
set_property(TARGET CoreAI3DLib PROPERTY INTERPROCEDURAL_OPTIMIZATION FALSE)
set_property(TARGET CoreAI3D PROPERTY INTERPROCEDURAL_OPTIMIZATION FALSE)

# Allow multiple symbol definitions due to mysql-connector-cpp bundling protobuf-lite
if(NOT WIN32 AND NOT USE_MYSQL)
    target_link_options(CoreAI3D PRIVATE -Wl,--allow-multiple-definition)
endif()

# Include directories for the executable
target_include_directories(CoreAI3D PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}  # Include current directory for main.cpp
    include  # Include directory for your project headers
    ${CMAKE_CURRENT_BINARY_DIR}  # Include generated protobuf headers
)

# Link the executable against CoreAI3DLib
target_link_libraries(CoreAI3D PRIVATE CoreAI3DLib)


# Copy config.json to build directory
add_custom_command(TARGET CoreAI3D POST_BUILD
    COMMAND ${CMAKE_COMMAND} -E make_directory $<TARGET_FILE_DIR:CoreAI3D>
    COMMAND ${CMAKE_COMMAND} -E copy_if_different ${CMAKE_SOURCE_DIR}/config.json $<TARGET_FILE_DIR:CoreAI3D>/config.json
    COMMENT "Copying config.json to executable directory"
    VERBATIM
)

add_custom_command(TARGET CoreAI3D POST_BUILD
    COMMAND ${CMAKE_COMMAND} -E make_directory $HOME/tools/CoreAI3D
    COMMAND ${CMAKE_COMMAND} -E copy_if_different $<TARGET_FILE:CoreAI3D> $HOME/tools/CoreAI3D/CoreAI3D
    COMMAND ${CMAKE_COMMAND} -E copy_if_different ${CMAKE_SOURCE_DIR}/config.json $HOME/tools/CoreAI3D/config.json
    # COMMAND ${CMAKE_COMMAND} -E copy_directory ${CMAKE_SOURCE_DIR}/linux_gui $HOME/tools/CoreAI3D/linux_gui
    COMMENT "Copying CoreAI3D executable to $HOME/tools/CoreAI3D"
    VERBATIM)

# Add post-build automation script (disabled for now)
# add_custom_command(TARGET CoreAI3D POST_BUILD
#     COMMAND ${CMAKE_COMMAND} -E echo "SKIP_POST_BUILD=$ENV{SKIP_POST_BUILD}"
#     COMMAND python3 /home/carlon/code/CoreAI3D/post_build_automation.py
#         --source-dir $<TARGET_FILE_DIR:CoreAI3D>
#         --build-dir $<TARGET_FILE_DIR:CoreAI3D>
#         --target-executable $<TARGET_FILE:CoreAI3D>
#         --workspace-dir /home/carlon/code/CoreAI3D
#         --skip-post "$ENV{SKIP_POST_BUILD}"
#     COMMENT "Running post-build automation script"
#     VERBATIM
# )

# After computing VALID_PROTOBUF_IMPORT_DIRS, print them for diagnostics
message(STATUS "Proto import dirs used for generation: ${VALID_PROTOBUF_IMPORT_DIRS}")
