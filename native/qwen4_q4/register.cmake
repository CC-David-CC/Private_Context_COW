# Configure the worker in the engine's directory to inherit geometry and
# platform compile definitions. Nested dependency projects need no worker.
if(CMAKE_CURRENT_SOURCE_DIR STREQUAL CMAKE_SOURCE_DIR AND NOT CMAKE_SCRIPT_MODE_FILE)
  # Use the same inline cache definition for every translation unit.
  find_program(PCC_PYTHON NAMES python3 REQUIRED)
  set(PCC_Q4_OVERLAY "${CMAKE_BINARY_DIR}/pcc-cache-include")
  set(PCC_Q4_CACHE_TOOL "${PCC_Q4_SOURCE_DIR}/cache_overlay.py")
  execute_process(COMMAND "${PCC_PYTHON}" -IBS "${PCC_Q4_CACHE_TOOL}"
                  "${CMAKE_SOURCE_DIR}/include" "${PCC_Q4_OVERLAY}"
                  COMMAND_ERROR_IS_FATAL ANY OUTPUT_QUIET)
  set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${PCC_Q4_CACHE_TOOL}"
               "${CMAKE_SOURCE_DIR}/include/strata/core/conversation_cache.hpp")
  include_directories(BEFORE "${PCC_Q4_OVERLAY}")
  cmake_language(DEFER CALL include "${PCC_Q4_SOURCE_DIR}/worker.cmake")
endif()
