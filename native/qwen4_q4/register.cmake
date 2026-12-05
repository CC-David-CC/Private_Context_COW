# Configure the worker in the engine's directory to inherit geometry and
# platform compile definitions. Nested dependency projects need no worker.
if(CMAKE_CURRENT_SOURCE_DIR STREQUAL CMAKE_SOURCE_DIR AND NOT CMAKE_SCRIPT_MODE_FILE)
  cmake_language(DEFER CALL include "${PCC_Q4_SOURCE_DIR}/worker.cmake")
endif()
