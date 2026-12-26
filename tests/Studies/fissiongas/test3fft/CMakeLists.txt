# FFT (PB_SPECTRAL) equivalent of the 3D four-grain hexagonal honeycomb Aagesen et al. (2019) case.
# Uses the exact same JSON coefficient generation workflow and Honeycomb.hpp geometry as test3.
fissiongas_coefficients(4 aagesen --monolithic)

set(CURRENT_EXE FissionGas3Dtest3fft)
create_test("${CURRENT_EXE}" "${CURRENT_EXE}" FALSE "3D FISSIONGAS FFT" 1
    -t 10 -dtmin 5 -dtmax 5 -nx 32 -ny 36 -nz 12 -o Saves)
set_tests_properties("${CURRENT_EXE}" PROPERTIES ENVIRONMENT "OMP_NUM_THREADS=1")
fissiongas_clean_saves("${CURRENT_EXE}")

fissiongas_variant_test(${CURRENT_EXE}Conserve ${CURRENT_EXE} 2 SavesConserve
    -t 10 -dtmin 5 -dtmax 5 -nx 32 -ny 36 -nz 12 -sf 0 -o SavesConserve)
set_tests_properties(${CURRENT_EXE}Conserve PROPERTIES ENVIRONMENT "OMP_NUM_THREADS=1")

fissiongas_inventory_check(${CURRENT_EXE}CheckVac ${CURRENT_EXE}Conserve
    SavesConserve/Hex3DFFT/time_specialized.csv rho_v_spectral_integral 1e-11)
fissiongas_inventory_check(${CURRENT_EXE}CheckGas ${CURRENT_EXE}Conserve
    SavesConserve/Hex3DFFT/time_specialized.csv rho_g_spectral_integral 1e-11)

fissiongas_variant_test(${CURRENT_EXE}_np4 ${CURRENT_EXE} 4 Saves_np4
    -t 10 -dtmin 5 -dtmax 5 -nx 32 -ny 36 -nz 12 -o Saves_np4)
set_tests_properties(${CURRENT_EXE}_np4 PROPERTIES PROCESSORS 4 ENVIRONMENT "OMP_NUM_THREADS=1")

add_test(NAME ${CURRENT_EXE}_mpi_compare
         COMMAND ${Python3_EXECUTABLE} -c
                 "import csv, math, sys; rows1 = list(csv.DictReader(open('Saves/Hex3DFFT/time_specialized.csv'))); rows4 = list(csv.DictReader(open('Saves_np4/Hex3DFFT/time_specialized.csv'))); assert rows1 and len(rows1) == len(rows4), (len(rows1), len(rows4)); bad = []; [(bad.append((i, k, 'keys')) if set(r1) != set(r4) else [bad.append((i, k, float(r1[k]), float(r4[k]))) for k in r1 if not (math.isfinite(float(r1[k])) and math.isfinite(float(r4[k])) and abs(float(r1[k]) - float(r4[k])) <= max(1e-13, 1e-10 * max(abs(float(r1[k])), abs(float(r4[k])))))]) for i, (r1, r4) in enumerate(zip(rows1, rows4)) for k in (['__keys__'] if set(r1) != set(r4) else ['__ok__'])]; print('OK', len(rows1), 'rows,', len(rows1[0]), 'columns matched') if not bad else (print('MISMATCH', bad[:10]), sys.exit(1))")
set_tests_properties(${CURRENT_EXE}_mpi_compare PROPERTIES
    DEPENDS "${CURRENT_EXE};${CURRENT_EXE}_np4"
    LABELS "3D FISSIONGAS FFT")
