# Modules généraux
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
from matplotlib.backends.backend_pdf import PdfPages
import yaml
import math
from collections import defaultdict
import time
import tracemalloc
import copy


# Modules perso
import config
from config import XVEL, YVEL, PRES
import grid_mod
import spatial_operators
from spatial_operators import get_evaluation_of_arbitrar_order_SUPG_physical_terms
import time_operators
import plots
from plots import makeSolutionsPlots, openGifWriters, closeGifWriters, openPdfWriters, closePdfWriters, makeObservableTablePlots, makeConvTestPlots
import solutions


####################################################################################################################

#                                         ROUTINE D'EVOLUTION EN TEMPS                                             #

####################################################################################################################



def getOneApproximateSolution(params, q_prep=[]):
    # PARAMETERS EXTRACTION
    ### grid parameters
    Nx, Ny, nGhost = params["grid_parameters"]["mesh_parameters"].values()

    ### time parameters
    finalTime, CFL = params["time_parameters"].values()

    ### plot parameters
    nbPlots = params["plot_parameters"]["nb_plots"]
    do_pdf_plot = (params["plot_parameters"]["do_pdf_plot"] == "y")
    do_gif_plot = (params["plot_parameters"]["do_gif_plot"] == "y")

    ### simulation choice
    simulationChoice = params["simulation_choice"]

    ### scheme choice
    schemeChoice = params["scheme_choice"]

    # stabilisation factor (SUPG) :
    alpha = params["stabilisation_factor"]

    ### observables choice 
    i_obs_list = params["observables_choices"]
    do_obs_table = plots.getDoObservablesTable(i_obs_list)



    # INITIALISATION
    ### grid creation 
    gridOp = grid_mod.gridOperator(params)
    iMin, iMax, jMin, jMax = gridOp.validGridIndices
    dx, dy = gridOp.steps
    h = gridOp.characteristic_size
    X, Y = gridOp.validGrid

    ### initialise time parameters
    currentIteration = 0
    lastCompletedIteration = 0
    currentTime = 0.0
    taux_progression = 0.25
    dt_apriori = min(dx, dy) * CFL

    ### time tables
    timeTable = [0.]
    divFluxTimeTable, updateTimeTable = np.zeros((2, int(2. * finalTime / dt_apriori + 1)))
    timeTable_1, timeTable_2 = np.zeros((2, int(2. * finalTime / dt_apriori + 1)))


    ### Initialise coefficients
    operators = yaml.load(open("operators.yaml"),Loader=yaml.SafeLoader)
    evolCoeffs = []
    if schemeChoice == 3 :
        evolCoeffs = spatial_operators.extract_operators(operators)
    elif schemeChoice == 4 :
        evolCoeffs = spatial_operators.extract_operators_improved(dx, dy)

    spacePolynOrder, nbSubTimeSteps, nbCorrections = params["order"].values()
    basisChoice = params["basis_choice"]
    modificationChoice = params["modifcation_choice"]

    ### Initialise data
    if spacePolynOrder == 0 :
        q = np.zeros((Nx + 2*nGhost, Ny + 2*nGhost, 3))
    else : 
        q = np.zeros((Nx + 2*nGhost, Ny + 2*nGhost, spacePolynOrder, spacePolynOrder, 3))
        evolCoeffs = spatial_operators.get_arbitrar_order_SUPG_weighted_evolution_operator_coeffs(basisChoice, modificationChoice, spacePolynOrder, dx, dy, alpha, h)
        massCoeffs = spatial_operators.get_arbitrar_order_SUPG_weighted_mass_operator_coeffs(basisChoice, modificationChoice, spacePolynOrder, dx, dy, alpha, h)

    if simulationChoice == 4 :
        q_prep = solutions.getSolution(currentTime, X, Y, simulationChoice, params["solution_parameters"])
        q[iMin:iMax+2, jMin:jMax+2] = q_prep
        q[iMin:iMax+2, jMin:jMax+2] = solutions.addPerturbation(q[iMin:iMax+1, jMin:jMax+1], X, Y, params["solution_parameters"])

    elif simulationChoice == 5 :
        q[iMin:iMax+2, jMin:jMax+2] = q_prep
        q[iMin:iMax+2, jMin:jMax+2] = solutions.addPerturbation(q[iMin:iMax+1, jMin:jMax+1], X, Y, params["solution_parameters"])

    else : 
        q[iMin:iMax+2, jMin:jMax+2] = solutions.getSolution(currentTime, X, Y, simulationChoice, params["solution_parameters"])

    ### Boundary conditions 
    if spacePolynOrder == 0 :
        if (simulationChoice == 3 or simulationChoice == 5):        # vortex simulation -> Dirichlet BC
            gridOp.dirichlet(q)
        else :                                                      # else (default) -> periodic BC 
            gridOp.periodize(q)
    else :
        if (simulationChoice == 3 or simulationChoice == 5):        # vortex simulation -> Dirichlet BC
            boundaryConditions = time_operators.dirichlet
        else :                                                      # else (default) -> periodic BC 
            boundaryConditions = time_operators.periodize
        boundaryConditions(q, iMin, iMax, jMin, jMax, nGhost)
    

    # # TEST ORDER 1:
    # params_order1 = params.copy()
    # q_order1 = q[:, :, 0, 0]



    if (any(np.array(i_obs_list) == 7)):
        physicalTerms = np.zeros_like(q)
    else :
        physicalTerms = []

    
    ### initial observables
    axes = (0, 1)
    if spacePolynOrder > 0 :
        axes = (0, 1, 2, 3)
    pdf_writers, gif_writers, doPlot, do_gif_plot, nbPlotsDone, timeBetweenPlots, Xvis, Yvis, \
        obs_tables_step, iterations_of_obs_table, normsTable, errorsTable, massesTable, physicalTermsNormsTable = \
        getInitialObservables(q, q_prep, finalTime, dt_apriori, gridOp, params, simulationChoice, do_obs_table, nbPlots, axes)

    #############################################################################################################



    # TIME LOOP : AVOID CLASS / DICTIONNARY LOOKUPS !
    # starting time of the loop
    startTimeLoop = time.time()
    divFluxTimeTable2, updateTimeTable2 = np.zeros((2, int(2. * finalTime / dt_apriori)))
    schemesCompTable = - np.ones(int(2. * finalTime / dt_apriori))
    q1 = q.copy()
    q2 = q.copy()
   
    if spacePolynOrder == 0 :   # FIRST ORDER SIMULATION
        if (any(np.array(i_obs_list) == 7)): # WE HAVE TO COMPUTE THE PHYSICAL TERMS
            while (abs(currentTime - finalTime) > 1.e-10) :
            
                # AJUSTEMENT EVENTUEL DU PAS DE TEMPS ET MAJ DU TEMPS ACTUEL
                dt, currentTime, doPlot, taux_progression = getAdaptedTimeUpdate(dt_apriori, currentTime, finalTime, do_obs_table, nbPlotsDone, timeBetweenPlots, doPlot, taux_progression)
                timeTable.append(currentTime)

                # MISE A JOUR
                currentIteration += 1
                q, physicalTerms = time_operators.getForwardEulerUpdateAndPhysicalTerms(q, dt, gridOp, iMin, iMax, jMin, jMax, dx, dy, schemeChoice, simulationChoice, evolCoeffs, \
                                                        divFluxTimeTable, updateTimeTable, currentIteration)

                lastCompletedIteration += 1

                # OBSERVABLES INTERMEDIAIRES EVENTUELLES
                doPlot, nbPlotsDone, iterations_of_obs_table, normsTable, errorsTable, massesTable, physicalTermsNormsTable \
                    = getIntermediateObservables(q, q_prep, physicalTerms, spacePolynOrder, currentTime, finalTime, lastCompletedIteration, X, Y, h, dx, dy, iMin, iMax, jMin, jMax, \
                                                params, do_obs_table, Xvis, Yvis, pdf_writers, gif_writers, doPlot, nbPlotsDone, do_pdf_plot, do_gif_plot, \
                                                obs_tables_step, iterations_of_obs_table, axes, normsTable, errorsTable, massesTable, physicalTermsNormsTable)
                
        else : 
            while (abs(currentTime - finalTime) > 1.e-10) :
                
                # AJUSTEMENT EVENTUEL DU PAS DE TEMPS ET MAJ DU TEMPS ACTUEL
                dt, currentTime, doPlot, taux_progression = getAdaptedTimeUpdate(dt_apriori, currentTime, finalTime, do_obs_table, nbPlotsDone, timeBetweenPlots, doPlot, taux_progression)
                timeTable.append(currentTime)
        
                # MISE A JOUR
                currentIteration += 1
                q = time_operators.getForwardEulerUpdate(q, dt, gridOp, iMin, iMax, jMin, jMax, dx, dy, schemeChoice, simulationChoice, evolCoeffs, \
                                                        divFluxTimeTable, updateTimeTable, currentIteration)

                # q1 = time_operators.getForwardEulerUpdate(q1, dt, gridOp, iMin, iMax, jMin, jMax, dx, dy, schemeChoice, simulationChoice, evolCoeffs, \
                #                                                     divFluxTimeTable, updateTimeTable, currentIteration)
    
                # q2 = time_operators.getForwardEulerUpdate(q2, dt, gridOp, iMin, iMax, jMin, jMax, dx, dy, -1, simulationChoice, evolCoeffsTest, \
                #                                                     divFluxTimeTable2, updateTimeTable2, currentIteration)
                # schemesCompTable[lastCompletedIteration] = np.max(abs(q1 - q2))
        
                lastCompletedIteration += 1
        
                # OBSERVABLES INTERMEDIAIRES EVENTUELLES
                doPlot, nbPlotsDone, iterations_of_obs_table, normsTable, errorsTable, massesTable, physicalTermsNormsTable \
                    = getIntermediateObservables(q, q_prep, physicalTerms, spacePolynOrder, currentTime, finalTime, lastCompletedIteration, X, Y, h, dx, dy, iMin, iMax, jMin, jMax, \
                                                params, do_obs_table, Xvis, Yvis, pdf_writers, gif_writers, doPlot, nbPlotsDone, do_pdf_plot, do_gif_plot, \
                                                obs_tables_step, iterations_of_obs_table, axes, normsTable, errorsTable, massesTable, physicalTermsNormsTable)


    else :          # ARBITRAR ORDER SIMULATION


        if any(np.array(i_obs_list) == 7) : # WE HAVE TO COMPUTE THE PHYSICAL TERMS
            while (abs(currentTime - finalTime) > 1.e-10) :
            
                # AJUSTEMENT EVENTUEL DU PAS DE TEMPS ET MAJ DU TEMPS ACTUEL
                dt, currentTime, doPlot, taux_progression = getAdaptedTimeUpdate(dt_apriori, currentTime, finalTime, do_obs_table, nbPlotsDone, timeBetweenPlots, doPlot, taux_progression)
                timeTable.append(currentTime)

                # MISE A JOUR
                currentIteration += 1

                # /!\ Le calcul des quantités physiques se fait dans le calcul de q^n+1 MAIS à t = t^n /!\
                if (lastCompletedIteration-1) % obs_tables_step == 0 :
                    q, physicalTerms = time_operators.getDeCUpdateANDPhysicalTerms(q, dt, spacePolynOrder, nbSubTimeSteps, nbCorrections, iMin, iMax, jMin, jMax, nGhost, massCoeffs, evolCoeffs, boundaryConditions)
                else :
                    q = time_operators.getDeCUpdate(q, dt, spacePolynOrder, nbSubTimeSteps, nbCorrections, iMin, iMax, jMin, jMax, nGhost, massCoeffs, evolCoeffs, boundaryConditions)

                lastCompletedIteration += 1

                # OBSERVABLES INTERMEDIAIRES EVENTUELLES
                doPlot, nbPlotsDone, iterations_of_obs_table, normsTable, errorsTable, massesTable, physicalTermsNormsTable \
                    = getIntermediateObservables(q, q_prep, physicalTerms, spacePolynOrder, currentTime, finalTime, lastCompletedIteration, X, Y, h, dx, dy, iMin, iMax, jMin, jMax, \
                                                params, do_obs_table, Xvis, Yvis, pdf_writers, gif_writers, doPlot, nbPlotsDone, do_pdf_plot, do_gif_plot, \
                                                obs_tables_step, iterations_of_obs_table, axes, normsTable, errorsTable, massesTable, physicalTermsNormsTable)
            
        else : 
            while (abs(currentTime - finalTime) > 1.e-10) :
                
                # AJUSTEMENT EVENTUEL DU PAS DE TEMPS ET MAJ DU TEMPS ACTUEL
                dt, currentTime, doPlot, taux_progression = getAdaptedTimeUpdate(dt_apriori, currentTime, finalTime, do_obs_table, nbPlotsDone, timeBetweenPlots, doPlot, taux_progression)
                timeTable.append(currentTime)

                # MISE A JOUR
                currentIteration += 1
                q = time_operators.getDeCUpdate(q, dt, spacePolynOrder, nbSubTimeSteps, nbCorrections, iMin, iMax, jMin, jMax, nGhost, massCoeffs, evolCoeffs, boundaryConditions)

                # print("ecart solutions : ", np.max(abs(q[:, :, 0, 0] - q_order1)))
        
                lastCompletedIteration += 1
        
                # OBSERVABLES INTERMEDIAIRES EVENTUELLES
                doPlot, nbPlotsDone, iterations_of_obs_table, normsTable, errorsTable, massesTable, physicalTermsNormsTable \
                    = getIntermediateObservables(q, q_prep, physicalTerms, spacePolynOrder, currentTime, finalTime, lastCompletedIteration, X, Y, h, dx, dy, iMin, iMax, jMin, jMax, \
                                                params, do_obs_table, Xvis, Yvis, pdf_writers, gif_writers, doPlot, nbPlotsDone, do_pdf_plot, do_gif_plot, \
                                                obs_tables_step, iterations_of_obs_table, axes, normsTable, errorsTable, massesTable, physicalTermsNormsTable)
                               
    #############################################################################################################



    # FIN DE LA BOUCLE EN TEMPS 
    ### Quelques prints
    endTimeLoop = time.time()
    print("Temps de calcul boucle : ", endTimeLoop - startTimeLoop)
    # print("type de la sortie q : ", q.dtype)
    # print("moyenne pour le calcul de divFLux  : ", np.sum(divFluxTimeTable[divFluxTimeTable > 0]) / lastCompletedIteration )
    # print("moyenne pour la mise à jour de q   : ", np.sum(updateTimeTable[updateTimeTable > 0]) / lastCompletedIteration )

    # print("2e schéma : ")
    # print("moyenne pour le calcul de divFLux  : ", np.sum(divFluxTimeTable2[divFluxTimeTable2 > 0]) / lastCompletedIteration )
    # print("moyenne pour la mise à jour de q   : ", np.sum(updateTimeTable2[updateTimeTable2 > 0]) / lastCompletedIteration )
    # print("max de l'écart entre les deux schémas : ", np.max(schemesCompTable))

    # plt.figure()
    # plt.title("comparaisons entre modSUPG et optModSUPG sur données aléatoires \n de valeurs entre 1e-3 et 1.e3")
    # iterationsList = np.arange(1, lastCompletedIteration)
    # plt.plot(iterationsList, schemesCompTable[1:lastCompletedIteration])
    # plt.xlabel("iterations")
    # plt.ylabel("$||q_1 - q_2||$")
    # plt.savefig("Plots/Tests/Modified_SUPG/Comparaison_opt")
    # plt.show()
    # plt.close()

    ### Dernière observable éventuelle 
    getLastObservables(q, q_prep, currentTime, gridOp, params, spacePolynOrder, evolCoeffs, do_obs_table, \
                       Xvis, Yvis, pdf_writers, gif_writers, nbPlots, do_pdf_plot, do_gif_plot, \
                       iterations_of_obs_table, timeTable, normsTable, errorsTable, massesTable, physicalTermsNormsTable)

    
    # FIN DE LA ROUTINE : ON RENVOIE LA VALEUR FINALE
    return q





def makePerturbedPreparedSimulation(params):

    preparationParams = copy.deepcopy(params)
    simulationChoice = params["simulation_choice"]
    if simulationChoice == 5 : # For vortex + pert : long time simu + add of perturbation
        
        # Modification of params in order to make the preparation
        preparationParams["simulation_choice"] = 3
        preparationParams["time_parameters"]["end_time"] = 50.
        preparationParams["observables_choices"] = []


        print("Préparation des données en cours...")
        q_prep = getOneApproximateSolution(preparationParams)

        print("\n" + "Début de la vraie simulation")
        getOneApproximateSolution(params, q_prep)


####################################################################################################################

#                                                 AUTRES ROUTINES                                                  #

####################################################################################################################



def getConvergenceTest(nList, params):
    
    finalTime, CFL = params["time_parameters"].values()
    supErrorsList = (-1.) * np.ones((len(nList), 3))
    L2ErrorsList = (-1.) * np.ones((len(nList), 3))
    plotLoc = params["plot_parameters"]["plot_loc"]
    xL, xR, yL, yR = params["grid_parameters"]["domain_parameters"].values()
    simulationChoice = params["simulation_choice"]
    scheme_name, scheme_short = plots.getSchemeKeys(params)
    simul_name, simul_short = plots.getSimulKeys(params)

    spacePolynOrder, nbSubTimeSteps, nbCorrections = params["order"].values()
    modificationChoice = params["modifcation_choice"]
    basisChoice = params["basis_choice"]
    alpha = params["stabilisation_factor"]

    axes = (0, 1)
    if spacePolynOrder >= 1:
        axes = (0, 1, 2, 3)

    hList = max(xR - xL, yR - yL) / (np.array(nList))
    compTimesTable = - np.ones(len(nList))
    compTimesTableStr = []

    params["grid_parameters"]["mesh_parameters"]["Nx"] = 1
    params["grid_parameters"]["mesh_parameters"]["Ny"] = 1
    print("Compilation de départ h = 1 || n = 1")
    deb = time.time()
    q = getOneApproximateSolution(params)
    fin = time.time()

    i = 0
    for n in nList :
        params["grid_parameters"]["mesh_parameters"]["Nx"] = n
        params["grid_parameters"]["mesh_parameters"]["Ny"] = n

        print("calcul de solution pour h = "+str(hList[i])+" || n = "+str(n))
        deb = time.time()
        q = getOneApproximateSolution(params)
        fin = time.time()
        compTimesTable[i] = fin - deb
        print(fin - deb)

        gridOp = grid_mod.gridOperator(params)
        X, Y = gridOp.validGrid
        iMin, iMax, jMin, jMax = gridOp.validGridIndices
        q_exact = solutions.getSolution(finalTime, X, Y, simulationChoice, params["solution_parameters"])
        
        supErrorsList[i] = np.max(abs(q[iMin:iMax+2, jMin:jMax+2] - q_exact), axis=axes)
        dx, dy = gridOp.steps
        L2ErrorsList[i] = np.sqrt(dx * dy * np.sum( (q[iMin:iMax+2, jMin:jMax+2] - q_exact)**2, axis=axes))

        print("Erreur sup : ", supErrorsList[i])
        print("Erreur L2 : ", L2ErrorsList[i])
        print()
        i += 1

        # Plotting successive figures
        # if (True) :
        if (False) :

            if spacePolynOrder > 0 :
                Xvis, Yvis = plots.getVisualisationGrid(params)
                q_vis = plots.getVisualisationData(q[iMin:iMax+2, jMin:jMax+2], params)
            else :
                Xvis = X
                Yvis = Y
                q_vis = q[iMin:iMax+2, jMin:jMax+2]
        
            plots_keys = [
                (XVEL, "U", "Vitesse U", "RdBu_r"),
                (YVEL, "V", "Vitesse V", "RdBu_r"),
                (PRES, "P", "Pression",  "viridis"),
            ]

            plots_keys = [
                (t[0], f"{simul_short}{scheme_short}{t[1]}_n{n}_CFL{CFL}" ) + t[2:]
                for t in plots_keys
            ]
        
            # FIGURES FOR APPROXIMATE SOLUTIONS
            for var, filename, title, cmap in plots_keys:
                fig, ax = plt.subplots()
                # cf = ax.contourf(X, Y, q[:, :, var], levels=numLevels, cmap=cmap)
                # ax.contour(X, Y, q[:, :, var], levels=numLevels, colors="k", linewidths=0.3)
                pcm = ax.pcolormesh(Xvis, Yvis, q_vis[:, :, var], cmap=cmap)
                # plt.colorbar(cf, ax=ax, label=title)
                plt.colorbar(pcm, ax=ax, label=title)
                ax.set_title(f"{simul_name} avec {scheme_name} : \n {title} à t={round(finalTime, 1)} et n = {n}, CFL = {CFL}")
                ax.set_xlabel("x")
                ax.set_ylabel("y")
                ax.set_aspect("equal")
                plt.tight_layout()
                plt.savefig(f"{plotLoc}{filename}.png")
                plt.close()

    compTimesTableStr = f"{compTimesTable[0]:>9.3e} | "
    for k in range(1, len(nList)-1):
        compTimesTableStr = compTimesTableStr + f"{compTimesTable[k]:>9.3e} | "
    compTimesTableStr = compTimesTableStr + f"{compTimesTable[len(nList)-1]:>9.3e}"

    # Writing content to a file
    with open(f"{plotLoc}Conv_{basisChoice}_{modificationChoice}_P{spacePolynOrder}M{nbSubTimeSteps}C{nbCorrections}.txt", 'a') as f:
        f.write(f"=== Test de DeC (P{spacePolynOrder}, M{nbSubTimeSteps}, C{nbCorrections}) sur {simul_name} === \n\n")
        f.write(f"Autres paramètres : alpha = {alpha:6.3e}, CFL = {round(CFL, 3)} \n\n")
        f.write(f"--- Erreurs en norme sup : \n")
        f.write(f"{'h':>12} | {'u':>14} | {'ordre':>14} | {'v':>14} | {'ordre':>14} | {'p':>14} | {'ordre':>14}\n")
        f.write("-" * 13 + ("+" + "-" * 16) * 6 + "" + "\n")
        f.write(f"{hList[0]:>12.3e} | {supErrorsList[0, XVEL]:>14.3e} | {" - ":>14} | {supErrorsList[0, YVEL]:>14.3e} | {" - ":>14} | {supErrorsList[0, PRES]:>14.3e} | {" - ":>14} \n")
        for k in range(1, len(hList)):
            ordre_sup_u =  (np.log(supErrorsList[k, XVEL]) - np.log(supErrorsList[k-1, XVEL])) / (np.log(hList[k]) - np.log(hList[k-1]))
            ordre_sup_v =  (np.log(supErrorsList[k, YVEL]) - np.log(supErrorsList[k-1, YVEL])) / (np.log(hList[k]) - np.log(hList[k-1]))
            ordre_sup_p =  (np.log(supErrorsList[k, PRES]) - np.log(supErrorsList[k-1, PRES])) / (np.log(hList[k]) - np.log(hList[k-1]))
            # f.write(f"{hList[k]:>12.3e} | {u_finalTime_sup_errors[k]:>14.3e} | {ordre_u:>14.3e} | {v_finalTime_sup_errors[k]:>14.3e} | {ordre_v:>14.3e} | {p_finalTime_sup_errors[k]:>14.3e} | {ordre_p:>14.3e} \n")
            f.write(f"{hList[k]:>12.3e} | {supErrorsList[k, XVEL]:>14.3e} | {round(ordre_sup_u, 3):>14} | {supErrorsList[k, YVEL]:>14.3e} | {round(ordre_sup_v, 3):>14} | {supErrorsList[k, PRES]:>14.3e} | {round(ordre_sup_p, 3):>14} \n")

        f.write(f"\n--- Erreurs en norme L2 : \n")
        f.write(f"{'h':>12} | {'u':>14} | {'ordre':>14} | {'v':>14} | {'ordre':>14} | {'p':>14} | {'ordre':>14}\n")
        f.write("-" * 13 + ("+" + "-" * 16) * 6 + "" + "\n")
        f.write(f"{hList[0]:>12.3e} | {L2ErrorsList[0, XVEL]:>14.3e} | {" - ":>14} | {L2ErrorsList[0, YVEL]:>14.3e} | {" - ":>14} | {L2ErrorsList[0, PRES]:>14.3e} | {" - ":>14} \n")
        for k in range(1, len(hList)):
            ordre_L2_u =  (np.log(L2ErrorsList[k, XVEL]) - np.log(L2ErrorsList[k-1, XVEL])) / (np.log(hList[k]) - np.log(hList[k-1]))
            ordre_L2_v =  (np.log(L2ErrorsList[k, YVEL]) - np.log(L2ErrorsList[k-1, YVEL])) / (np.log(hList[k]) - np.log(hList[k-1]))
            ordre_L2_p =  (np.log(L2ErrorsList[k, PRES]) - np.log(L2ErrorsList[k-1, PRES])) / (np.log(hList[k]) - np.log(hList[k-1]))
            # f.write(f"{hList[k]:>12.3e} | {u_finalTime_L2_errors[k]:>14.3e} | {ordre_u:>14.3e} | {v_finalTime_L2_errors[k]:>14.3e} | {ordre_v:>14.3e} | {p_finalTime_L2_errors[k]:>14.3e} | {ordre_p:>14.3e} \n")
            f.write(f"{hList[k]:>12.3e} | {L2ErrorsList[k, XVEL]:>14.3e} | {round(ordre_L2_u, 3):>14} | {L2ErrorsList[k, YVEL]:>14.3e} | {round(ordre_L2_v, 3):>14} | {L2ErrorsList[k, PRES]:>14.3e} | {round(ordre_L2_p, 3):>14} \n")
        f.write("\n" + "Temps de calculs : " + compTimesTableStr + "\n" * 3)
        # f.write("\n" * 3)


    # REFERENCE SOLUTION PLOT
    # if True :
    if False :
        n = 200
        params["grid_parameters"]["mesh_parameters"]["Nx"] = n
        params["grid_parameters"]["mesh_parameters"]["Ny"] = n

        gridOp = grid_mod.gridOperator(params)
        X, Y = gridOp.validGrid

        # Plotting successive figures
        if (True) :
        # if (False) :

            if spacePolynOrder > 0 :
                Xvis, Yvis = plots.getVisualisationGrid(params)
            else :
                Xvis = X
                Yvis = Y
            
            q_exact = solutions.getSolution(finalTime, Xvis, Yvis, simulationChoice, params["solution_parameters"])
        
            plots_keys = [
                (XVEL, "u_ex", "Vitesse u exacte", "RdBu_r"),
                (YVEL, "v_ex", "Vitesse v exacte", "RdBu_r"),
                (PRES, "p_ex", "Pression exacte",  "viridis"),
            ]

            plots_keys = [
                (t[0], f"{simul_short}{t[1]}_n{n}" ) + t[2:]
                for t in plots_keys
            ]
        
            # FIGURES FOR APPROXIMATE SOLUTIONS
            for var, filename, title, cmap in plots_keys:
                fig, ax = plt.subplots()
                # cf = ax.contourf(X, Y, q[:, :, var], levels=numLevels, cmap=cmap)
                # ax.contour(X, Y, q[:, :, var], levels=numLevels, colors="k", linewidths=0.3)
                # plt.colorbar(cf, ax=ax, label=title)
                pcm = ax.pcolormesh(Xvis, Yvis, q_exact[:, :, var], cmap=cmap)
                plt.colorbar(pcm, ax=ax, label=title)
                ax.set_title(f"{simul_name} exacte : \n {title} à t={round(finalTime, 1)} et n = {n}")
                ax.set_xlabel("x")
                ax.set_ylabel("y")
                ax.set_aspect("equal")
                plt.tight_layout()
                plt.savefig(f"{plotLoc}{filename}.png")
                plt.close()


    makeConvTestPlots(hList, supErrorsList, L2ErrorsList, params)




####################################################################################################################

#                                                 AUTRES ROUTINES                                                  #

####################################################################################################################


def getAdaptedTimeUpdate(dt_apriori, currentTime, finalTime, do_obs_table, nbPlotsDone, timeBetweenbPlots, doPlot, taux_progression):
    if any(do_obs_table[1:4]) :
        if (currentTime + dt_apriori > finalTime) :
            dt = finalTime - currentTime
            currentTime = finalTime
            doPlot = False # The last plot is kept outside of the loop, switch to true if past inside
        elif (currentTime + dt_apriori > nbPlotsDone * timeBetweenbPlots) :
            dt = nbPlotsDone * timeBetweenbPlots - currentTime
            currentTime = nbPlotsDone * timeBetweenbPlots

            doPlot = True
        else :
            dt = dt_apriori
            currentTime += dt_apriori
    else :
        if (currentTime + dt_apriori > finalTime) :
            dt = finalTime - currentTime
            currentTime = finalTime
        else :
            dt = dt_apriori
            currentTime += dt_apriori

        if ( abs(currentTime - finalTime * taux_progression) < 0.5 * dt_apriori ):
            print(" - progression du calcul : " + str( 100 * round(taux_progression, 3) )+"%")
            taux_progression += 0.25
            

    return dt, currentTime, doPlot, taux_progression






def getInitialObservables(q, q_prep, finalTime, dt_apriori, grid, params, simulationChoice, do_obs_table, nbPlots, axes):
    
    iMin, iMax, jMin, jMax = grid.validGridIndices
    dx, dy = grid.steps
    h = grid.characteristic_size

    # Liste des sorties:
    ### Liées à des plots de solution
    pdf_writers = []
    gif_writers = []
    doPlot = False
    do_gif_plot = params["plot_parameters"]["do_gif_plot"]
    nbPlotsDone = 1
    timeBetweenPlots = 2 * finalTime # Default : Only eventual plot is at the end : "currentTime + dt_apriori > nbPlotsDone * timeBetweenPlots" never true
    Xvis, Yvis = [], []

    ### Liées à des observables autres sur les solutions
    obs_tables_step = 0
    iterations_of_obs_table = []
    normsTable = []
    errorsTable = []
    massesTable = []
    physicalTermsNormsTable = []

    currentTime = 0.
    # a_priori_nb_iter_margin = 2 * int(finalTime / dt_apriori)     # a priori number of iterations

    if any(do_obs_table[4:7+1]):
        a_priori_nb_iter = int(finalTime / dt_apriori)     # a priori number of iterations
        if a_priori_nb_iter < 400 :
            obs_tables_step = 1
        else :
            obs_tables_step = int(a_priori_nb_iter / 400)

        # obs_tables_step = 1

        print("obs_tables_step :     ", obs_tables_step)

        iterations_of_obs_table = [0]
    
    if any(do_obs_table[1:4]) :
        Xvis, Yvis = plots.getVisualisationGrid(grid, params)

        pdf_writers = openPdfWriters(do_obs_table, params)
        gif_writers = openGifWriters(do_obs_table, params)

        if (nbPlots > 1) :
            q_valid = q[iMin:iMax+2, jMin:jMax+2] # WE ONLY EXTRACT q OVER THE VALID MESH (+ WE ADD THE BORDERS)
            if do_obs_table[1] :
                i_obs = 1
                makeSolutionsPlots(Xvis, Yvis, q_valid, [], currentTime, i_obs, params, h, pdf_writers, gif_writers) # plots : pdf et/ou gif
            if do_obs_table[2] :
                i_obs = 2
                makeSolutionsPlots(Xvis, Yvis, q_valid, q_prep, currentTime, i_obs, params, h, pdf_writers, gif_writers) # plots : pdf et/ou gif
            if do_obs_table[3] :
                i_obs = 3
                makeSolutionsPlots(Xvis, Yvis, q_valid, [], currentTime, i_obs, params, h, pdf_writers, gif_writers) # plots : pdf et/ou gif
            nbPlotsDone = 1
        else :
            do_gif_plot = False

        
        if simulationChoice == 3 : # If we do vortex : only one plot for exact solution !
            params["plot_parameters"]["do_exact_pdf_plot"] = " "
            params["plot_parameters"]["do_exact_gif_plot"] = " "

        
        ### Plot intervalls
        if nbPlots > 1 :
            timeBetweenPlots = finalTime / (1. * (nbPlots - 1))


    if (do_obs_table[4]): # Sup norm of the solution (stability purposes)
        normsTable.append(np.max(abs(q[iMin:iMax+2, jMin:jMax+2]), axis=axes))
    
    if (do_obs_table[5]): # Sup errors (consistency / convergence purposes) 1st ELEMENT ...[0] UNUSED !!!!
        errorsTable.append(np.array([np.nan, np.nan, np.nan]))

    if (do_obs_table[6]): # total masses
        spacePolynOrder = params["order"]["space_polyn_order"]
        massesTable.append(dx * dy * np.sum(q[iMin:iMax+1, jMin:jMax+1], axis=axes)) / max(1, spacePolynOrder) ** 2


    return pdf_writers, gif_writers, doPlot, do_gif_plot, nbPlotsDone, timeBetweenPlots, Xvis, Yvis, \
        obs_tables_step, iterations_of_obs_table, normsTable, errorsTable, massesTable, physicalTermsNormsTable





def getIntermediateObservables(q, q_prep, physicalTerms, spacePolynOrder, currentTime, finalTime, lastCompletedIteration, X, Y, h, dx, dy, iMin, iMax, jMin, jMax, \
                               params, do_obs_table, Xvis, Yvis, pdf_writers, gif_writers, doPlot, nbPlotsDone, do_pdf_plot, do_gif_plot, \
                               obs_tables_step, iterations_of_obs_table, axes, normsTable, errorsTable, massesTable, physicalTermsNormsTable):

    if any(do_obs_table[1:4]) :
        if (doPlot and (do_pdf_plot or do_gif_plot)) :
            print("Plot ! temps de simulation : "+str(round(currentTime, 5)))
            q_valid = q[iMin:iMax+2, jMin:jMax+2] # WE ONLY EXTRACT q OVER THE VALID MESH (+ WE ADD THE BORDERS)

            if (do_obs_table[1]):
                i_obs = 1
                makeSolutionsPlots(Xvis, Yvis, q_valid, [], currentTime, i_obs, params, h, pdf_writers, gif_writers) # plots : pdf et/ou gif
            if (do_obs_table[2]):
                i_obs = 2
                makeSolutionsPlots(Xvis, Yvis, q_valid, q_prep, currentTime, i_obs, params, h, pdf_writers, gif_writers) # plots : pdf et/ou gif
            if (do_obs_table[3]):
                i_obs = 3
                makeSolutionsPlots(Xvis, Yvis, q_valid, [], currentTime, i_obs, params, h, pdf_writers, gif_writers) # plots : pdf et/ou gif
        
            nbPlotsDone += 1
            doPlot = False

    # addObservation = True
    # addPhysicalTermsObservation = True
    if any(do_obs_table[4:7+1]):
        addObservation = lastCompletedIteration % obs_tables_step == 0 or abs(currentTime-finalTime) < 1.e-15
        addPhysicalTermsObservation = (lastCompletedIteration-1) % obs_tables_step == 0

        if addObservation :
            iterations_of_obs_table.append(lastCompletedIteration)


    if (do_obs_table[4] and addObservation): # Sup norm of the solution (stability purposes)
        normsTable.append(np.max(abs(q[iMin:iMax+2, jMin:jMax+2]), axis=axes))
    
    if (do_obs_table[5] and addObservation): # Sup errors (consistency / convergence purposes) 
        q_exact = solutions.getSolution(currentTime, X, Y, params["simulation_choice"], params["solution_parameters"])
        errorsTable.append(np.max(abs(q[iMin:iMax+2, jMin:jMax+2] - q_exact), axis=axes))

    if (do_obs_table[6] and addObservation): # total masses
        massesTable.append(dx * dy * np.sum(q[iMin:iMax+1, jMin:jMax+1], axis=axes))
    
    if (do_obs_table[7] and addPhysicalTermsObservation): # grad P and div U
        if spacePolynOrder > 0 :
            physicalTermsNormsTable.append(np.array([np.max(abs(physicalTerms[iMin:iMax+1, jMin:jMax+1, :, :, :-1])), np.max(abs(physicalTerms[iMin:iMax+1, jMin:jMax+1, :, :, -1]))]))
        else :
            physicalTermsNormsTable.append(np.array([np.max(abs(physicalTerms[iMin:iMax+1, jMin:jMax+1, :-1])), np.max(abs(physicalTerms[iMin:iMax+1, jMin:jMax+1, -1]))]))
    
    return doPlot, nbPlotsDone, iterations_of_obs_table, normsTable, errorsTable, massesTable, physicalTermsNormsTable





def getLastObservables(q, q_prep, currentTime, grid, params, spacePolynOrder, evolCoeffs, do_obs_table, \
                       Xvis, Yvis, pdf_writers, gif_writers, nbPlots, do_pdf_plot, do_gif_plot, \
                       iterations_of_obs_table, timeTable, normsTable, errorsTable, massesTable, physicalTermsNormsTable):
    
    iMin, iMax, jMin, jMax = grid.validGridIndices
    h = grid.characteristic_size
   
    if (do_obs_table[1] or do_obs_table[2] or do_obs_table[3]):
        if (nbPlots >= 1 and (do_pdf_plot or do_gif_plot)) :
            q_valid = q[iMin:iMax+2, jMin:jMax+2] # WE ONLY EXTRACT q OVER THE VALID MESH (+ WE ADD THE BORDERS)

            if do_obs_table[1] :
                i_obs = 1
                makeSolutionsPlots(Xvis, Yvis, q_valid, [], currentTime, i_obs, params, h, pdf_writers, gif_writers) # plots : pdf et/ou gif
            if do_obs_table[2] :
                i_obs = 2
                makeSolutionsPlots(Xvis, Yvis, q_valid, q_prep, currentTime, i_obs, params, h, pdf_writers, gif_writers) # plots : pdf et/ou gif
            if do_obs_table[3] :
                i_obs = 3
                makeSolutionsPlots(Xvis, Yvis, q_valid, [], currentTime, i_obs, params, h, pdf_writers, gif_writers) # plots : pdf et/ou gif

            closePdfWriters(pdf_writers)
            closeGifWriters(gif_writers)

    if (any(do_obs_table[4:7+1])):
        iterations_of_obs_table = np.array(iterations_of_obs_table)
        times_of_obs = np.zeros(len(iterations_of_obs_table))
        for k, i in enumerate(iterations_of_obs_table) :
            times_of_obs[k] = timeTable[i]
        # print("iterations_of_obs_table : \n", iterations_of_obs_table)

    if (do_obs_table[4]): # Sup norm of the solution (stability purposes)
        i_obs = [4]
        normsTable = np.array(normsTable)
        # print("normsTable : \n", normsTable)
        print("Max sur |u| : ", np.max(normsTable[:, XVEL]))
        print("Max sur |v| : ", np.max(normsTable[:, YVEL]))
        print("Max sur |p| : ", np.max(normsTable[:, PRES]))
        print(" ")
        makeObservableTablePlots(i_obs, times_of_obs, normsTable, params, h)
    
    if (do_obs_table[5]): # Sup errors (consistency / convergence purposes) 
        i_obs = [5]
        errorsTable = np.array(errorsTable)
        print("Max de l'erreur sur u : ", np.max(errorsTable[1:, XVEL]))
        print("Max de l'erreur sur v : ", np.max(errorsTable[1:, YVEL]))
        print("Max de l'erreur sur p : ", np.max(errorsTable[1:, PRES]))
        print(" ")
        makeObservableTablePlots(i_obs, times_of_obs, errorsTable, params, h)
    
    if (do_obs_table[6]): # Total mass (conservativity purposes) 
        i_obs = [6]
        massesTable = np.array(massesTable)
        print("Max de masse totale de u : ", np.max(massesTable[:, XVEL]))
        print("Max de masse totale de v : ", np.max(massesTable[:, YVEL]))
        print("Max de masse totale de p : ", np.max(massesTable[:, PRES]))
        print(" ")
        makeObservableTablePlots(i_obs, times_of_obs, massesTable, params, h)
    
    if (do_obs_table[7]): # ||grad P|| et ||div U||
        i_obs = [7]

        schemeChoice = params["scheme_choice"]
        dx, dy = grid.steps

        if spacePolynOrder > 0 :
            physicalTerms = spatial_operators.get_evaluation_of_arbitrar_order_SUPG_physical_terms(q, iMin, iMax, jMin, jMax, spacePolynOrder, evolCoeffs)
            physicalTermsNormsTable.append(np.array([np.max(abs(physicalTerms[iMin:iMax+1, jMin:jMax+1, :, :, :-1])), np.max(abs(physicalTerms[iMin:iMax+1, jMin:jMax+1, :, :, -1]))]))
        else :
            physicalTerms = spatial_operators.getApproxDivFluxAndPhysicalTerms(q, grid, iMin, iMax, jMin, jMax, dx, dy, schemeChoice, evolCoeffs)[1]
            physicalTermsNormsTable.append(np.array([np.max(abs(physicalTerms[iMin:iMax+1, jMin:jMax+1, :-1])), np.max(abs(physicalTerms[iMin:iMax+1, jMin:jMax+1, -1]))]))
            
        physicalTermsNormsTable = np.array(physicalTermsNormsTable)
        if len(times_of_obs) == len(physicalTermsNormsTable) - 1 :
            print("Manque un temps : le temps final (?). On l'ajoute")
            times_of_obs = np.concatenate((times_of_obs, [currentTime]))
        elif len(times_of_obs) == len(physicalTermsNormsTable) :
            print("Les tailles concordent ! On ne fait rien !")
        else :
            print("len(times_of_obs) : ", len(times_of_obs))
            print("len(physicalTermsNormsTable) : ", len(physicalTermsNormsTable))
            raise Exception("getLastObservables physicalTerms : Problème de taille autre !")

        
        print("Max de |grad P| : ", np.max(physicalTermsNormsTable[:, 0]))
        print("Max de |div U| : ", np.max(physicalTermsNormsTable[:, 1]))
        # print("|grad P| : \n ", physicalTermsNormsTable[:, 0])
        # print("|div U| : \n ", physicalTermsNormsTable[:, 1])
        print(" ")
        makeObservableTablePlots(i_obs, times_of_obs, physicalTermsNormsTable, params, h)