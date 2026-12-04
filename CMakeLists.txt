cmake_minimum_required(VERSION 3.8)
project(webots_simulation)

find_package(ament_cmake REQUIRED)
find_package(ament_cmake_python REQUIRED)

ament_python_install_package(${PROJECT_NAME})

install(
  DIRECTORY resource
  DESTINATION share/${PROJECT_NAME}
)

# worlds/ is symlinked rather than copied, even under --symlink-install:
# install(DIRECTORY) copies the .wbt files once at build time, so every edit
# Webots makes to a world -- and every edit made *for* Webots -- has to be
# rebuilt back into share/ before the simulator sees it. The symlink makes the
# installed world the source world.
install(CODE "
  execute_process(
    COMMAND ${CMAKE_COMMAND} -E create_symlink
      \"${CMAKE_CURRENT_SOURCE_DIR}/worlds\"
      \"\${CMAKE_INSTALL_PREFIX}/share/${PROJECT_NAME}/worlds\"
  )
")

ament_package()
