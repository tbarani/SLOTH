# Integration tests for direct in-process SLOTH <-> alouette::core FFT coupling.
# Each executable is self-verifying and registered on np=1 and np=4.
function(sloth_add_fft_test name)
  set(exe "FFT2D_${name}")
  add_executable(${exe} "${name}/main.cpp")
  target_link_libraries(${exe} PRIVATE Sloth)
  target_include_directories(${exe} PUBLIC $<BUILD_INTERFACE:${CMAKE_SOURCE_DIR}/tests>)
  set_compile_options(${exe})
  add_dependencies(tests ${exe})
  foreach(np 1 4)
    add_test(NAME "FFT.2D.${name}.np${np}"
             COMMAND ${CMAKE_COMMAND} -E env OMP_NUM_THREADS=1
                     ${MPIEXEC_EXECUTABLE} ${MPIEXEC_NUMPROC_FLAG} ${np}
                     ${MPIEXEC_PREFLAGS} $<TARGET_FILE:${exe}> ${MPIEXEC_POSTFLAGS})
    set_tests_properties("FFT.2D.${name}.np${np}" PROPERTIES
                         LABELS "2D;FFT"
                         PROCESSORS ${np}
                         TIMEOUT 180)
  endforeach()
endfunction()

sloth_add_fft_test(thermal_laminate)
sloth_add_fft_test(mechanics_inclusion)
sloth_add_fft_test(poromech_bubble_amr)
sloth_add_fft_test(spectral_allen_cahn)
sloth_add_fft_test(spectral_cahn_hilliard)
sloth_add_fft_test(coupled_fft_ch_fem_heat)
