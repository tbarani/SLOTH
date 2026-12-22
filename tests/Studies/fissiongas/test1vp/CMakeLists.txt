# Variable-pressure grand-potential fission-gas bicrystal study with Kelly AMR:
# overpressurized intergranular bubble on a horizontal grain boundary (vdW and CS EOS).
# FissionGasCoefficients.hpp is generated from coefficients.json in the build directory.
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS
             ${CMAKE_CURRENT_SOURCE_DIR}/coefficients.json)
execute_process(
    COMMAND ${Python3_EXECUTABLE} ${BUILD_SCRIPT_DIR}/GenerateCoefficient.py -r -f
            ${CMAKE_CURRENT_SOURCE_DIR}/coefficients.json
    WORKING_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR}
    RESULT_VARIABLE generation_result)
if(NOT generation_result EQUAL 0)
    message(FATAL_ERROR "GenerateCoefficient.py failed in ${CMAKE_CURRENT_SOURCE_DIR}")
endif()

set(CURRENT_EXE FissionGas2Dtest1vp)

# Short AMR run of the overpressurized intergranular bubble (vdW EOS, implicit Euler).
create_test("${CURRENT_EXE}" "${CURRENT_EXE}" FALSE "2D FISSIONGAS" 2
    -amr -elm_amr 2 -erm_amr 1e-2 -t 5 -dt 0.2 -dtmax 1 -dx 4)
fissiongas_clean_saves("${CURRENT_EXE}")

# Same short AMR run with the conservative BDF2 scheme (-mbdf2, outputs in SavesBDF2).
fissiongas_bdf2_test("${CURRENT_EXE}" 2
    -amr -elm_amr 2 -erm_amr 1e-2 -t 5 -dt 0.2 -dtmax 1 -dx 4)

# Same short AMR run with the Carnahan-Starling EOS (outputs in SavesCS).
fissiongas_variant_test("${CURRENT_EXE}CS" "${CURRENT_EXE}" 2 SavesCS
    -eos cs -o SavesCS -amr -elm_amr 2 -erm_amr 1e-2 -t 5 -dt 0.2 -dtmax 1 -dx 4)

# Reference comparisons of the species inventories and bubble integrals (AMR tolerance as in
# test2).
create_col_comparison("Compare${CURRENT_EXE}" "time_specialized.csv"
    "Saves/BicrystalOverP/time_specialized.csv" "2;3;11;12;13;14;15;16" relativeEpsilon 1e-4 FALSE
    "${CURRENT_EXE}" "2D FISSIONGAS")
create_col_comparison("Compare${CURRENT_EXE}BDF2" "bdf2_time_specialized.csv"
    "SavesBDF2/BicrystalOverP/time_specialized.csv" "2;3;11;12;13;14;15;16" relativeEpsilon 1e-4 FALSE
    "${CURRENT_EXE}BDF2" "2D FISSIONGAS")
create_col_comparison("Compare${CURRENT_EXE}CS" "cs_time_specialized.csv"
    "SavesCS/BicrystalOverP/time_specialized.csv" "2;3;11;12;13;14;15;16" relativeEpsilon 1e-4 FALSE
    "${CURRENT_EXE}CS" "2D FISSIONGAS")

# Conservation of gas (column rho_g_integral; outer vacancy walls are open mu_v = 0). Measured
# relative drift under AMR + rebalancing is ~5e-8.
fissiongas_inventory_check("${CURRENT_EXE}GasInventory" "${CURRENT_EXE}"
    "Saves/BicrystalOverP/time_specialized.csv" rho_g_integral 1e-4)
fissiongas_inventory_check("${CURRENT_EXE}BDF2GasInventory" "${CURRENT_EXE}BDF2"
    "SavesBDF2/BicrystalOverP/time_specialized.csv" rho_g_integral 1e-4)
fissiongas_inventory_check("${CURRENT_EXE}CSGasInventory" "${CURRENT_EXE}CS"
    "SavesCS/BicrystalOverP/time_specialized.csv" rho_g_integral 1e-4)
