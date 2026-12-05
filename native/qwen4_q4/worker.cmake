set(bootstrap "${CMAKE_CURRENT_SOURCE_DIR}/src/program/generate.cpp")
file(SHA256 "${bootstrap}" bootstrap_hash)
if(NOT bootstrap_hash STREQUAL "4524659970fda39645c8cf8daae1d8ac2a7c8f0730c1999d6b5bc461dadd3db9")
  message(FATAL_ERROR "PCC Q4 requires the pinned Strata engine bootstrap")
endif()
find_program(PCC_PATCH patch REQUIRED)
set(pcc_bootstrap "${CMAKE_CURRENT_BINARY_DIR}/pcc_q4_serve.cpp")
execute_process(COMMAND "${PCC_PATCH}" --silent --output "${pcc_bootstrap}"
                        "${bootstrap}" "${PCC_Q4_SOURCE_DIR}/serve.patch"
                COMMAND_ERROR_IS_FATAL ANY)
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS
             "${bootstrap}" "${PCC_Q4_SOURCE_DIR}/serve.patch")
add_executable(pcc-qwen4-q4 "${pcc_bootstrap}")
target_include_directories(pcc-qwen4-q4 PRIVATE "${PCC_Q4_SOURCE_DIR}"
                           "$<TARGET_PROPERTY:strata,INCLUDE_DIRECTORIES>")
target_link_libraries(pcc-qwen4-q4 PRIVATE strata_engine strata_prefill strata_spec CUDA::cudart)
