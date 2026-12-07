# Modules généraux
import numpy as np
from numba import njit
import time

# Modules perso
import config
from config import XVEL, YVEL, PRES
import grid_mod
from spatial_operators import getApproxDivFlux, getApproxDivFluxAndPhysicalTerms, \
  get_evaluation_of_arbitrar_order_SUPG_weighted_evolution_operator, get_evaluation_of_arbitrar_order_SUPG_weighted_mass_operator
import spatial_operators


####################################################################################################################

#                                                 FIRST ORDER UPDATE                                               #

####################################################################################################################


def getForwardEulerUpdate(q, dt, grid, iMin, iMax, jMin, jMax, dx, dy, schemeChoice, simulationChoice, operatorsCoeff, \
                          divFluxTimeTable, updateTimeTable, currentIteration):
    
    # CALCUL DE DIV.FLUXES
    t0 = time.time()
    divF = getApproxDivFlux(q, grid, iMin, iMax, jMin, jMax, dx, dy, schemeChoice, operatorsCoeff)
    t1 = time.time()

    divFluxTimeTable[currentIteration] = t1 - t0
        
    # MISES À JOUR
    t2 = time.time()
    q[iMin:iMax+1, jMin:jMax+1] += - dt * divF[iMin:iMax+1, jMin:jMax+1]
    t3 = time.time()

    updateTimeTable[currentIteration] = t3 - t2

    ### Conditions de bords
    if (simulationChoice == 3 or simulationChoice == 5):     # vortex simulation : Dirichlet BC
        grid.dirichlet(q)
    else :                                                   # else (default) : periodic BC 
        grid.periodize(q) 

    return q



def getForwardEulerUpdateAndPhysicalTerms(q, dt, grid, iMin, iMax, jMin, jMax, dx, dy, schemeChoice, simulationChoice, operatorsCoeff, \
                                          divFluxTimeTable, updateTimeTable, currentIteration):
    
    # CALCUL DE DIV.FLUXES
    t0 = time.time()
    divF, physicalTerms = getApproxDivFluxAndPhysicalTerms(q, grid, iMin, iMax, jMin, jMax, dx, dy, schemeChoice, operatorsCoeff)
    t1 = time.time()

    divFluxTimeTable[currentIteration] = t1 - t0
        
    # MISES À JOUR
    t2 = time.time()
    q[iMin:iMax+1, jMin:jMax+1] += - dt * divF[iMin:iMax+1, jMin:jMax+1]
    t3 = time.time()

    updateTimeTable[currentIteration] = t3 - t2

    ### Conditions de bords
    if (simulationChoice == 3 or simulationChoice == 5):     # vortex simulation : Dirichlet BC
        grid.dirichlet(q)
    else :                                                   # else (default) : periodic BC 
        grid.periodize(q) 

    return q, physicalTerms




####################################################################################################################

#                                                     DeC UPDATE                                                   #

####################################################################################################################


# REMEMBER : iMax's value is the same as iMin one's 
@njit
def periodize(q, iMin, iMax, jMin, jMax, nGhost):

    # BANDES
    # bande verticale à gauche 
    q[:iMin, jMin:jMax+1] = q[iMax-nGhost+1:iMax+1, jMin:jMax+1]

    # bande verticale à droite
    q[iMax+1:, jMin:jMax+1] = q[iMin:iMin+nGhost, jMin:jMax+1]

    # bande horizontale en bas
    q[iMin:iMax+1, :jMin] = q[iMin:iMax+1, jMax-nGhost+1:jMax+1]

    # bande horizontale en haut
    q[iMin:iMax+1, jMax+1:] = q[iMin:iMax+1, jMin:jMin+nGhost]

    # COINS
    # bas gauche 
    q[:iMin, :jMin] = q[iMax-nGhost+1:iMax+1, jMax-nGhost+1:jMax+1]

    # bas droit 
    q[iMax+1:, :jMin] = q[iMin:iMin+nGhost, jMax-nGhost+1:jMax+1]

    # haut gauche 
    q[:iMin, jMax+1:] = q[iMax-nGhost+1:iMax+1, jMin:jMin+nGhost]

    # bas droit 
    q[iMax+1:, jMax+1:] = q[iMin:iMin+nGhost, jMin:jMin+nGhost]

    return q



# REMEMBER : iMax's value is the same as iMin one's 
@njit
def dirichlet(q, iMin, iMax, jMin, jMax, nGhost) :

    # Dirichlet homogène 0 pour les vitesses
    # bande verticale à gauche 
    q[:iMin, :] = 0.
    q[iMin, :, 0] = 0.

    # bande verticale à droite
    q[iMax+1:, :] = 0.

    # bande horizontale en bas
    q[:, :jMin] = 0.
    q[:, jMin, :, 0] = 0.

    # bande horizontale en haut
    q[:, jMax+1:] = 0.

    # Dirichlet homogène 1 pour la pression
    # bande verticale à gauche 
    q[:iMin, :, :, :, PRES] = 1.
    q[iMin, :, 0, :, PRES] = 1.

    # bande verticale à droite
    q[iMax+1:, :, :, :, PRES] = 1.

    # bande horizontale en bas
    q[:, :jMin, :, :, PRES] = 1.
    q[:, jMin, :, 0, PRES] = 1.

    # bande horizontale en haut
    q[:, jMax+1:, :, :, PRES] = 1.

    return q



@njit
def getLagInterpPolynCoefs(X):
  N = len(X)
  A = np.zeros((N, N))
  for i in range(N):
      for j in range(N):
          A[i, j] = (X[j])**i

  coeffMat = np.linalg.inv(A)
  return coeffMat



@njit
def getGLoPoints(nPoints):

  if nPoints == 2:
    pointsList = np.array([-1., 1.])
  if nPoints == 3:
    pointsList = np.array([-1., 0., 1.])
  if nPoints == 4:
    pointsList = np.array([-1., - np.sqrt(5.) / 5., np.sqrt(5) / 5., 1.])
  if nPoints == 5:
    pointsList = np.array([-1., - np.sqrt(21.) / 7., 0., np.sqrt(21) / 7., 1.])
  
  return pointsList



@njit
def getGLoBasisFunctionsSubIntegrals(nPoints):
  points = getGLoPoints(nPoints)
  coeffMat = getLagInterpPolynCoefs(points)

  interpPoints = np.zeros((nPoints, nPoints))
  for i in range(nPoints):
    for j in range(1, nPoints):
       interpPoints[i, j] = ((points[j])**(i+1) - (-1)**(i+1)) / (i+1.)

  vals = coeffMat @ interpPoints

  return 0.5 * vals



@njit
def getDeCUpdate(q, dt, spacePolynOrder, nbSubTimeSteps, nbCorrections, iMin, iMax, jMin, jMax, nGhost, massCoeffs, evolCoeffs, boundaryConditions):
    # WATCH OUT : WE HAVE q^{(p), 0} = q AND q^{(0), m} = q

    M = nbSubTimeSteps # Number of subtime nodes - 1
    # INITIALISATION DES VARIABLES : TOUS LES q 
    shape = np.shape(q)
    q_current_stage = np.zeros(shape + (M+1,))
    first_stage_time_weights_sums = np.zeros(M+1)
    weighted_evolved_q_m_current_stage = np.zeros(shape + (M+1,))
    weighted_sum_of_weighted_evolved_q_m_current_stage = np.zeros(shape)
    weighted_massed_current_stage_differences = np.zeros(shape + (M+1,))
    last_weighted_massed_current_stage_differences = np.zeros(shape)
    q_next_stage = np.zeros(shape + (M+1,))

    # TIME WEIGHTS theta^m_r
    theta = getGLoBasisFunctionsSubIntegrals(M+1)

    # INITIAL STAGE : q^{(0), m} = q_n : so we do nothing
    # PLUS : We have q^{(p), 0} = q_n for all p
    q_current_stage[:, :, :, :, :, 0] = q.copy()    # We have q^{(p), 0} = q_n for all p
    weighted_evolved_q_m_current_stage[:, :, :, :, :, 0] = get_evaluation_of_arbitrar_order_SUPG_weighted_evolution_operator(q_current_stage[:, :, :, :, :, 0], iMin, iMax, jMin, jMax, spacePolynOrder, evolCoeffs)

    if nbCorrections == 1 :
      q_next_stage[:, :, :, :, :, M] = q - dt * weighted_evolved_q_m_current_stage[:, :, :, :, :, 0]
      q_next_stage[:, :, :, :, :, M] = boundaryConditions(q_next_stage[:, :, :, :, :, M], iMin, iMax, jMin, jMax, nGhost)
      return q_next_stage[:, :, :, :, :, M]
    
    # FIRST STAGE : EASY TO COMPUTE : STILL NO NEED OF THE MASS
    for m in range(1, M+1):
      first_stage_time_weights_sums[m] =  np.sum(theta[:, m])

    for i in range(iMin, iMax+1):
      for j in range(jMin, jMax+1):
        for k in range(spacePolynOrder):
          for l in range(spacePolynOrder):
            for var in [XVEL, YVEL, PRES]:
              for m in range(1, M+1):
                q_next_stage[i, j, k, l, var, m] = q[i, j, k, l, var] - dt * first_stage_time_weights_sums[m] * weighted_evolved_q_m_current_stage[i, j, k, l, var, 0]

    q_next_stage[:, :, :, :, :, 1:] = boundaryConditions(q_next_stage[:, :, :, :, :, 1:], iMin, iMax, jMin, jMax, nGhost)
    q_current_stage[:, :, :, :, :, 1:] = q_next_stage[:, :, :, :, :, 1:].copy()



    # INTERMEDIATE STAGES
    for p in range(2, nbCorrections):
      # print("intermediate stage")
      for m in range(1, M+1):
        weighted_evolved_q_m_current_stage[:, :, :, :, :, m] = get_evaluation_of_arbitrar_order_SUPG_weighted_evolution_operator(q_current_stage[:, :, :, :, :, m], iMin, iMax, jMin, jMax, spacePolynOrder, evolCoeffs)
        weighted_massed_current_stage_differences[:, :, :, :, :, m] = get_evaluation_of_arbitrar_order_SUPG_weighted_mass_operator(q_current_stage[:, :, :, :, :, m] - q, iMin, iMax, jMin, jMax, spacePolynOrder, massCoeffs)

      for i in range(iMin, iMax+1):
        for j in range(jMin, jMax+1):
          for k in range(spacePolynOrder):
            for l in range(spacePolynOrder):
              for var in [XVEL, YVEL, PRES]:
                for m in range(1, M+1):
                  weighted_sum_of_weighted_evolved_q_m_current_stage[i, j, k, l, var] = theta[0, m] * weighted_evolved_q_m_current_stage[i, j, k, l, var, 0]
                  for r in range(1, M+1):
                    weighted_sum_of_weighted_evolved_q_m_current_stage[i, j, k, l, var] += theta[r, m] * weighted_evolved_q_m_current_stage[i, j, k, l, var, r]

                  q_next_stage[i, j, k, l, var, m] = q_current_stage[i, j, k, l, var, m] \
                                                      - weighted_massed_current_stage_differences[i, j, k, l, var, m] \
                                                      - dt * weighted_sum_of_weighted_evolved_q_m_current_stage[i, j, k, l, var]
      
      q_next_stage[:, :, :, :, :, 1:] = boundaryConditions(q_next_stage[:, :, :, :, :, 1:], iMin, iMax, jMin, jMax, nGhost)
      q_current_stage[:, :, :, :, :, 1:] = q_next_stage[:, :, :, :, :, 1:].copy()

  

    # LAST STAGE P : ONLY COMPUTE q^{(nbCorrections), M}
    for m in range(1, M+1):
      weighted_evolved_q_m_current_stage[:, :, :, :, :, m] = get_evaluation_of_arbitrar_order_SUPG_weighted_evolution_operator(q_current_stage[:, :, :, :, :, m], iMin, iMax, jMin, jMax, spacePolynOrder, evolCoeffs)

    last_weighted_massed_current_stage_differences = get_evaluation_of_arbitrar_order_SUPG_weighted_mass_operator(q_current_stage[:, :, :, :, :, M] - q, iMin, iMax, jMin, jMax, spacePolynOrder, massCoeffs)

    for i in range(iMin, iMax+1):
      for j in range(jMin, jMax+1):
        for k in range(spacePolynOrder):
          for l in range(spacePolynOrder):
            for var in [XVEL, YVEL, PRES]:
              weighted_sum_of_weighted_evolved_q_m_current_stage[i, j, k, l, var] = theta[0, M] * weighted_evolved_q_m_current_stage[i, j, k, l, var, 0]
              for r in range(1, M+1):
                weighted_sum_of_weighted_evolved_q_m_current_stage[i, j, k, l, var] += theta[r, M] * weighted_evolved_q_m_current_stage[i, j, k, l, var, r]

              q_next_stage[i, j, k, l, var, M] = q_current_stage[i, j, k, l, var, M] \
                                            - last_weighted_massed_current_stage_differences[i, j, k, l, var] \
                                            - dt * weighted_sum_of_weighted_evolved_q_m_current_stage[i, j, k, l, var]


    q_next_stage[:, :, :, :, :, M] = boundaryConditions(q_next_stage[:, :, :, :, :, M], iMin, iMax, jMin, jMax, nGhost)

    return q_next_stage[:, :, :, :, :, M]





@njit
def getDeCUpdateANDPhysicalTerms(q, dt, spacePolynOrder, nbSubTimeSteps, nbCorrections, iMin, iMax, jMin, jMax, nGhost, massCoeffs, evolCoeffs, boundaryConditions):
    # WATCH OUT : WE HAVE q^{(p), 0} = q AND q^{(0), m} = q

    M = nbSubTimeSteps # Number of subtime nodes - 1
    # INITIALISATION DES VARIABLES : TOUS LES q 
    shape = np.shape(q)
    q_current_stage = np.zeros(shape + (M+1,))
    first_stage_time_weights_sums = np.zeros(M+1)
    weighted_evolved_q_m_current_stage = np.zeros(shape + (M+1,))
    weighted_sum_of_weighted_evolved_q_m_current_stage = np.zeros(shape)
    weighted_massed_current_stage_differences = np.zeros(shape + (M+1,))
    last_weighted_massed_current_stage_differences = np.zeros(shape)
    q_next_stage = np.zeros(shape + (M+1,))

    # TIME WEIGHTS theta^m_r
    theta = getGLoBasisFunctionsSubIntegrals(M+1)

    # INITIAL STAGE : q^{(0), m} = q_n : so we do nothing
    # PLUS : We have q^{(p), 0} = q_n for all p
    q_current_stage[:, :, :, :, :, 0] = q.copy()    # We have q^{(p), 0} = q_n for all p
    weighted_evolved_q_m_current_stage[:, :, :, :, :, 0], physical_terms = spatial_operators.get_evaluation_of_arbitrar_order_SUPG_weighted_evolution_operator_AND_physical_terms(q_current_stage[:, :, :, :, :, 0], iMin, iMax, jMin, jMax, spacePolynOrder, evolCoeffs)

    if nbCorrections == 1 :
      q_next_stage[:, :, :, :, :, M] = q - dt * weighted_evolved_q_m_current_stage[:, :, :, :, :, 0]
      q_next_stage[:, :, :, :, :, M] = boundaryConditions(q_next_stage[:, :, :, :, :, M], iMin, iMax, jMin, jMax, nGhost)
      return q_next_stage[:, :, :, :, :, M], physical_terms
    
    # FIRST STAGE : EASY TO COMPUTE : STILL NO NEED OF THE MASS
    for m in range(1, M+1):
      first_stage_time_weights_sums[m] =  np.sum(theta[:, m])

    for i in range(iMin, iMax+1):
      for j in range(jMin, jMax+1):
        for k in range(spacePolynOrder):
          for l in range(spacePolynOrder):
            for var in [XVEL, YVEL, PRES]:
              for m in range(1, M+1):
                q_next_stage[i, j, k, l, var, m] = q[i, j, k, l, var] - dt * first_stage_time_weights_sums[m] * weighted_evolved_q_m_current_stage[i, j, k, l, var, 0]

    q_next_stage[:, :, :, :, :, 1:] = boundaryConditions(q_next_stage[:, :, :, :, :, 1:], iMin, iMax, jMin, jMax, nGhost)
    q_current_stage[:, :, :, :, :, 1:] = q_next_stage[:, :, :, :, :, 1:].copy()



    # INTERMEDIATE STAGES
    for p in range(2, nbCorrections):
      # print("intermediate stage")
      for m in range(1, M+1):
        weighted_evolved_q_m_current_stage[:, :, :, :, :, m] = get_evaluation_of_arbitrar_order_SUPG_weighted_evolution_operator(q_current_stage[:, :, :, :, :, m], iMin, iMax, jMin, jMax, spacePolynOrder, evolCoeffs)
        weighted_massed_current_stage_differences[:, :, :, :, :, m] = get_evaluation_of_arbitrar_order_SUPG_weighted_mass_operator(q_current_stage[:, :, :, :, :, m] - q, iMin, iMax, jMin, jMax, spacePolynOrder, massCoeffs)

      for i in range(iMin, iMax+1):
        for j in range(jMin, jMax+1):
          for k in range(spacePolynOrder):
            for l in range(spacePolynOrder):
              for var in [XVEL, YVEL, PRES]:
                for m in range(1, M+1):
                  weighted_sum_of_weighted_evolved_q_m_current_stage[i, j, k, l, var] = theta[0, m] * weighted_evolved_q_m_current_stage[i, j, k, l, var, 0]
                  for r in range(1, M+1):
                    weighted_sum_of_weighted_evolved_q_m_current_stage[i, j, k, l, var] += theta[r, m] * weighted_evolved_q_m_current_stage[i, j, k, l, var, r]

                  q_next_stage[i, j, k, l, var, m] = q_current_stage[i, j, k, l, var, m] \
                                                      - weighted_massed_current_stage_differences[i, j, k, l, var, m] \
                                                      - dt * weighted_sum_of_weighted_evolved_q_m_current_stage[i, j, k, l, var]
      
      q_next_stage[:, :, :, :, :, 1:] = boundaryConditions(q_next_stage[:, :, :, :, :, 1:], iMin, iMax, jMin, jMax, nGhost)
      q_current_stage[:, :, :, :, :, 1:] = q_next_stage[:, :, :, :, :, 1:].copy()

  

    # LAST STAGE P : ONLY COMPUTE q^{(nbCorrections), M}
    for m in range(1, M+1):
      weighted_evolved_q_m_current_stage[:, :, :, :, :, m] = get_evaluation_of_arbitrar_order_SUPG_weighted_evolution_operator(q_current_stage[:, :, :, :, :, m], iMin, iMax, jMin, jMax, spacePolynOrder, evolCoeffs)

    last_weighted_massed_current_stage_differences = get_evaluation_of_arbitrar_order_SUPG_weighted_mass_operator(q_current_stage[:, :, :, :, :, M] - q, iMin, iMax, jMin, jMax, spacePolynOrder, massCoeffs)

    for i in range(iMin, iMax+1):
      for j in range(jMin, jMax+1):
        for k in range(spacePolynOrder):
          for l in range(spacePolynOrder):
            for var in [XVEL, YVEL, PRES]:
              weighted_sum_of_weighted_evolved_q_m_current_stage[i, j, k, l, var] = theta[0, M] * weighted_evolved_q_m_current_stage[i, j, k, l, var, 0]
              for r in range(1, M+1):
                weighted_sum_of_weighted_evolved_q_m_current_stage[i, j, k, l, var] += theta[r, M] * weighted_evolved_q_m_current_stage[i, j, k, l, var, r]

              q_next_stage[i, j, k, l, var, M] = q_current_stage[i, j, k, l, var, M] \
                                            - last_weighted_massed_current_stage_differences[i, j, k, l, var] \
                                            - dt * weighted_sum_of_weighted_evolved_q_m_current_stage[i, j, k, l, var]


    q_next_stage[:, :, :, :, :, M] = boundaryConditions(q_next_stage[:, :, :, :, :, M], iMin, iMax, jMin, jMax, nGhost)

    return q_next_stage[:, :, :, :, :, M], physical_terms




@njit
def getTestDeCUpdate(q, dt, spacePolynOrder, nbSubTimeSteps, nbCorrections, iMin, iMax, jMin, jMax, nGhost, massCoeffs, evolCoeffs, q_exact):
    # WATCH OUT : WE HAVE q^{(p), 0} = q AND q^{(0), m} = q

    M = nbSubTimeSteps # Number of subtime nodes - 1
    # INITIALISATION DES VARIABLES : TOUS LES q 
    shape = np.shape(q)
    q_current_stage = np.zeros(shape + (M+1,))
    first_stage_time_weights_sums = np.zeros(M+1)
    weighted_evolved_q_m_current_stage = np.zeros(shape + (M+1,))
    weighted_sum_of_weighted_evolved_q_m_current_stage = np.zeros(shape)
    weighted_massed_current_stage_differences = np.zeros(shape + (M+1,))
    last_weighted_massed_current_stage_differences = np.zeros(shape)
    q_next_stage = np.zeros(shape + (M+1,))
    errors = - np.ones(nbCorrections)

    # TIME WEIGHTS theta^m_r
    theta = getGLoBasisFunctionsSubIntegrals(M+1)

    # INITIAL STAGE : q^{(0), m} = q_n : so we do nothing
    # PLUS : We have q^{(p), 0} = q_n for all p
    q_current_stage[:, :, :, :, :, 0] = q.copy()    # We have q^{(p), 0} = q_n for all p
    weighted_evolved_q_m_current_stage[:, :, :, :, :, 0] = get_evaluation_of_arbitrar_order_SUPG_weighted_evolution_operator(q_current_stage[:, :, :, :, :, 0], iMin, iMax, jMin, jMax, spacePolynOrder, evolCoeffs)

    if nbCorrections == 1 :
      q_next_stage[:, :, :, :, :, M] = q - dt * weighted_evolved_q_m_current_stage[:, :, :, :, :, 0]
      q_next_stage[:, :, :, :, :, M] = periodize(q_next_stage[:, :, :, :, :, M], iMin, iMax, jMin, jMax, nGhost)
      errors[0] = np.max(np.abs(q_next_stage[:, :, :, :, :, M] - q_exact))
      return q_next_stage[:, :, :, :, :, M], errors
    
    # FIRST STAGE : EASY TO COMPUTE : STILL NO NEED OF THE MASS
    for m in range(1, M+1):
      first_stage_time_weights_sums[m] =  np.sum(theta[:, m])

    for i in range(iMin, iMax+1):
      for j in range(jMin, jMax+1):
        for k in range(spacePolynOrder):
          for l in range(spacePolynOrder):
            for var in [XVEL, YVEL, PRES]:
              for m in range(1, M+1):
                q_next_stage[i, j, k, l, var, m] = q[i, j, k, l, var] - dt * first_stage_time_weights_sums[m] * weighted_evolved_q_m_current_stage[i, j, k, l, var, 0]

    q_next_stage[:, :, :, :, :, 1:] = periodize(q_next_stage[:, :, :, :, :, 1:], iMin, iMax, jMin, jMax, nGhost)
    q_current_stage[:, :, :, :, :, 1:] = q_next_stage[:, :, :, :, :, 1:].copy()
    errors[0] = np.max(np.abs(q_next_stage[:, :, :, :, :, M] - q_exact))
    # print("stage 1 complété ! ecart de valeurs : ")
    # for m in range(1, M+1):
    #   print(f" - Au sous-noeud {m} : ")
    #   print("   - pour u : ", np.max(q_current_stage[:, :, :, :, XVEL, m]) - np.min(q_current_stage[:, :, :, :, XVEL, m]))
    #   print("   - pour v : ", np.max(q_current_stage[:, :, :, :, YVEL, m]) - np.min(q_current_stage[:, :, :, :, YVEL, m]))
    #   print("   - pour p : ", np.max(q_current_stage[:, :, :, :, PRES, m]) - np.min(q_current_stage[:, :, :, :, PRES, m]))

    # print(q_current_stage[:, :, :, :, XVEL, 1])



    # INTERMEDIATE STAGES
    for p in range(2, nbCorrections):
      for m in range(1, M+1):
        weighted_evolved_q_m_current_stage[:, :, :, :, :, m] = get_evaluation_of_arbitrar_order_SUPG_weighted_evolution_operator(q_current_stage[:, :, :, :, :, m], iMin, iMax, jMin, jMax, spacePolynOrder, evolCoeffs)
        weighted_massed_current_stage_differences[:, :, :, :, :, m] = get_evaluation_of_arbitrar_order_SUPG_weighted_mass_operator(q_current_stage[:, :, :, :, :, m] - q, iMin, iMax, jMin, jMax, spacePolynOrder, massCoeffs)

      for i in range(iMin, iMax+1):
        for j in range(jMin, jMax+1):
          for k in range(spacePolynOrder):
            for l in range(spacePolynOrder):
              for var in [XVEL, YVEL, PRES]:
                for m in range(1, M+1):
                  weighted_sum_of_weighted_evolved_q_m_current_stage[i, j, k, l, var] = theta[0, m] * weighted_evolved_q_m_current_stage[i, j, k, l, var, 0]
                  for r in range(1, M+1):
                    weighted_sum_of_weighted_evolved_q_m_current_stage[i, j, k, l, var] += theta[r, m] * weighted_evolved_q_m_current_stage[i, j, k, l, var, r]

                  q_next_stage[i, j, k, l, var, m] = q_current_stage[i, j, k, l, var, m] \
                                                      - weighted_massed_current_stage_differences[i, j, k, l, var, m] \
                                                      - dt * weighted_sum_of_weighted_evolved_q_m_current_stage[i, j, k, l, var]
      
      q_next_stage[:, :, :, :, :, 1:] = periodize(q_next_stage[:, :, :, :, :, 1:], iMin, iMax, jMin, jMax, nGhost)
      q_current_stage[:, :, :, :, :, 1:] = q_next_stage[:, :, :, :, :, 1:].copy()
      errors[p-1] = np.max(np.abs(q_next_stage[:, :, :, :, :, M] - q_exact))
      # print(f"stage {p} complété ! ecart de valeurs : ")
      # print(" - pour u : ", np.max(q_current_stage[:, :, :, :, XVEL]) - np.min(q_current_stage[:, :, :, :, XVEL]))
      # print(" - pour v : ", np.max(q_current_stage[:, :, :, :, YVEL]) - np.min(q_current_stage[:, :, :, :, YVEL]))
      # print(" - pour p : ", np.max(q_current_stage[:, :, :, :, PRES]) - np.min(q_current_stage[:, :, :, :, PRES]))
  


    # LAST STAGE P : ONLY COMPUTE q^{(nbCorrections), M}
    for m in range(1, M+1):
      weighted_evolved_q_m_current_stage[:, :, :, :, :, m] = get_evaluation_of_arbitrar_order_SUPG_weighted_evolution_operator(q_current_stage[:, :, :, :, :, m], iMin, iMax, jMin, jMax, spacePolynOrder, evolCoeffs)

    last_weighted_massed_current_stage_differences = get_evaluation_of_arbitrar_order_SUPG_weighted_mass_operator(q_current_stage[:, :, :, :, :, M] - q, iMin, iMax, jMin, jMax, spacePolynOrder, massCoeffs)

    for i in range(iMin, iMax+1):
      for j in range(jMin, jMax+1):
        for k in range(spacePolynOrder):
          for l in range(spacePolynOrder):
            for var in [XVEL, YVEL, PRES]:
              weighted_sum_of_weighted_evolved_q_m_current_stage[i, j, k, l, var] = theta[0, M] * weighted_evolved_q_m_current_stage[i, j, k, l, var, 0]
              for r in range(1, M+1):
                weighted_sum_of_weighted_evolved_q_m_current_stage[i, j, k, l, var] += theta[r, M] * weighted_evolved_q_m_current_stage[i, j, k, l, var, r]

              q_next_stage[i, j, k, l, var, M] = q_current_stage[i, j, k, l, var, M] \
                                            - last_weighted_massed_current_stage_differences[i, j, k, l, var] \
                                            - dt * weighted_sum_of_weighted_evolved_q_m_current_stage[i, j, k, l, var]


    q_next_stage[:, :, :, :, :, M] = periodize(q_next_stage[:, :, :, :, :, M], iMin, iMax, jMin, jMax, nGhost)
    errors[nbCorrections-1] = np.max(np.abs(q_next_stage[:, :, :, :, :, M] - q_exact))
    # print(f"dernier stage complété ! ecart de valeurs : ")
    # print(" - pour u : ", np.max(q_next_stage[:, :, :, :, XVEL, M]) - np.min(q_next_stage[:, :, :, :, XVEL, M]))
    # print(" - pour v : ", np.max(q_next_stage[:, :, :, :, YVEL, M]) - np.min(q_next_stage[:, :, :, :, YVEL, M]))
    # print(" - pour p : ", np.max(q_next_stage[:, :, :, :, PRES, M]) - np.min(q_next_stage[:, :, :, :, PRES, M]))

    return q_next_stage[:, :, :, :, :, M], errors