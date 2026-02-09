CMAKE_MINIMUM_REQUIRED(VERSION 3.10)
PROJECT(hccl_test)

# 设置C++标准
SET(CMAKE_CXX_STANDARD 11)
SET(CMAKE_CXX_STANDARD_REQUIRED ON)

# 设置构建类型，默认为Debug
IF(NOT CMAKE_BUILD_TYPE)
    SET(CMAKE_BUILD_TYPE Debug)
ENDIF()

# 根据构建类型设置编译选项
IF(CMAKE_BUILD_TYPE STREQUAL "Debug")
    SET(CMAKE_CXX_FLAGS_DEBUG "${CMAKE_CXX_FLAGS_DEBUG} -g -O0 -Wall -Wextra -Wno-unused-parameter")
    ADD_DEFINITIONS(-DDEBUG)
    MESSAGE(STATUS "Building in Debug mode")
ELSEIF(CMAKE_BUILD_TYPE STREQUAL "Release")
    SET(CMAKE_CXX_FLAGS_RELEASE "${CMAKE_CXX_FLAGS_RELEASE} -O3 -DNDEBUG -Wno-unused-parameter")
    MESSAGE(STATUS "Building in Release mode")
ENDIF()

# 根据用户名确定ascend_toolkit默认安装路径
IF(DEFINED ENV{USER} AND "$ENV{USER}" STREQUAL "root")
    SET(DEFAULT_ASCEND_CANN_PACKAGE_PATH "/usr/local/Ascend/ascend-toolkit/latest" CACHE
        PATH "ASCEND CANN package default installation directory for root user"
    )
ELSE()
    SET(DEFAULT_ASCEND_CANN_PACKAGE_PATH "$ENV{HOME}/Ascend/ascend-toolkit/latest" CACHE
        PATH "ASCEND CANN package default installation directory for other user"
    )
ENDIF()

# 根据环境变量确定ascend_toolkit安装路径
IF(DEFINED ASCEND_CANN_PACKAGE_PATH)
    # SKIP
ELSEIF(DEFINED ENV{ASCEND_HOME_PATH})
    SET(ASCEND_CANN_PACKAGE_PATH "$ENV{ASCEND_HOME_PATH}" CACHE
        PATH "ASCEND CANN package installation directory" FORCE
    )
ELSE()
    SET(ASCEND_CANN_PACKAGE_PATH "${DEFAULT_ASCEND_CANN_PACKAGE_PATH}" CACHE
        PATH "ASCEND CANN package installation directory"
    )
ENDIF()
MESSAGE(STATUS "ASCEND_CANN_PACKAGE_PATH: ${ASCEND_CANN_PACKAGE_PATH}")

# 根据whereis mpirun确定MPI安装路径
EXECUTE_PROCESS(COMMAND whereis mpirun
    OUTPUT_VARIABLE MPI_WHEREIS_OUTPUT
    OUTPUT_STRIP_TRAILING_WHITESPACE
)
STRING(REGEX REPLACE "^mpirun: ([^ ]+)/bin/mpirun.*" "\\1" MPI_HOME_DIR "${MPI_WHEREIS_OUTPUT}")
MESSAGE(STATUS "MPI_HOME_DIR: ${MPI_HOME_DIR}")

# 确定根目录
GET_FILENAME_COMPONENT(ROOT_DIR ${CMAKE_SOURCE_DIR}/../ ABSOLUTE)
MESSAGE(STATUS "ROOT_DIR: ${ROOT_DIR}")

# 如果没有设置USE_CANN_HCCL则设置为OFF, 使用自己编译的版本
IF(NOT DEFINED USE_CANN_HCCL)
    SET(USE_CANN_HCCL OFF)
ENDIF()
IF(USE_CANN_HCCL)
    SET(HCCL_INC_DIR ${ASCEND_CANN_PACKAGE_PATH}/include)
    SET(HCCL_LIB_SO ${ASCEND_CANN_PACKAGE_PATH}/lib64/libhccl.so)
    SET(HCCL_LIB_ALG_SO ${ASCEND_CANN_PACKAGE_PATH}/lib64/libhccl_alg.so)
ELSE()
    SET(HCCL_INC_DIR ${ROOT_DIR}/inc)
    SET(HCCL_LIB_SO ${ROOT_DIR}/build/src/domain/collective_communication/framework/libhccl.so)
    SET(HCCL_LIB_ALG_SO ${ROOT_DIR}/build/src/domain/collective_communication/algorithm/libhccl_alg.so)
ENDIF()
MESSAGE(STATUS "HCCL_INC_DIR: ${HCCL_INC_DIR}")
MESSAGE(STATUS "HCCL_LIB_SO: ${HCCL_LIB_SO}")
MESSAGE(STATUS "HCCL_LIB_ALG_SO: ${HCCL_LIB_ALG_SO}")

# 添加子目录
ADD_SUBDIRECTORY(src/gdb)
ADD_SUBDIRECTORY(src/mpi)
