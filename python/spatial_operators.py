# Modules généraux
import numpy as np
from numpy import sqrt
from numba import njit

# Modules perso
import config
from config import XVEL, YVEL, PRES
import grid_mod




####################################################################################################################

#                                                 CLASSICAL UPWIND                                                 #

####################################################################################################################



def get_UPWIND_divFlux(q, grid):
    iMin, iMax, jMin, jMax = grid.validGridIndices
    dx, dy = grid.steps 
    
    divF = np.zeros((np.shape(q)))

    ### u component
    divF[iMin:iMax+1, jMin:jMax+1, XVEL] =  \
        0.5 / dx * \
        (1. * q[iMin+1:iMax+2, jMin:jMax+1, PRES] \
        - 1. * q[iMin-1:iMax, jMin:jMax+1, PRES]) \
        - 0.5 / dx * \
        (1. * q[iMin+1:iMax+2, jMin:jMax+1, XVEL] \
        - 2. * q[iMin:iMax+1, jMin:jMax+1, XVEL] \
        + 1. * q[iMin-1:iMax, jMin:jMax+1, XVEL])

    ### v component 
    divF[iMin:iMax+1, jMin:jMax+1, YVEL] =  \
        0.5 / dy * \
        (1. * q[iMin:iMax+1, jMin+1:jMax+2, PRES] \
        - 1. * q[iMin:iMax+1, jMin-1:jMax, PRES]) \
        - 0.5 / dy * \
        (1. * q[iMin:iMax+1, jMin+1:jMax+2, YVEL] \
        - 2. * q[iMin:iMax+1, jMin:jMax+1, YVEL] \
        + 1. * q[iMin:iMax+1, jMin-1:jMax, YVEL])


    ### p component 
    divF[iMin:iMax+1, jMin:jMax+1, PRES] =  \
        0.5 / dx * \
        (1. * q[iMin+1:iMax+2, jMin:jMax+1, XVEL] \
        - 1. * q[iMin-1:iMax, jMin:jMax+1, XVEL]) \
        + 0.5 / dy * \
        (1. * q[iMin:iMax+1, jMin+1:jMax+2, YVEL] \
        - 1. * q[iMin:iMax+1, jMin-1:jMax, YVEL]) \
        - 0.5 / dx * \
        (1. * q[iMin+1:iMax+2, jMin:jMax+1, PRES] \
        - 2. * q[iMin:iMax+1, jMin:jMax+1, PRES] \
        + 1. * q[iMin-1:iMax, jMin:jMax+1, PRES]) \
        - 0.5 / dy * \
        (1. * q[iMin:iMax+1, jMin+1:jMax+2, PRES] \
        - 2. * q[iMin:iMax+1, jMin:jMax+1, PRES] \
        + 1. * q[iMin:iMax+1, jMin-1:jMax, PRES])

    return divF



####################################################################################################################

#                                                   SUPG STANDARD                                                  #

####################################################################################################################



def get_SUPG_developped_divFlux(q, grid):
    iMin, iMax, jMin, jMax = grid.validGridIndices
    dx, dy = grid.steps 
    
    divF = np.zeros((np.shape(q)))

    ### u component

    divF[iMin:iMax+1, jMin:jMax+1, XVEL] =  \
    1. / (dx * dy) * \
    ( \
    dx/2. * \
      ( - 1. * ( 1. * q[iMin+1:iMax+2, jMin+1:jMax+2, XVEL] \
                + 4. * q[iMin+1:iMax+2, jMin:jMax+1, XVEL] \
                + 1. * q[iMin+1:iMax+2, jMin-1:jMax, XVEL]) \
        + 2. * ( 1. * q[iMin:iMax+1, jMin+1:jMax+2, XVEL] \
                + 4. * q[iMin:iMax+1, jMin:jMax+1, XVEL] \
                + 1. * q[iMin:iMax+1, jMin-1:jMax, XVEL]) \
        - 1. * ( 1. * q[iMin-1:iMax, jMin+1:jMax+2, XVEL] \
                + 4. * q[iMin-1:iMax, jMin:jMax+1, XVEL] \
                + 1. * q[iMin-1:iMax, jMin-1:jMax, XVEL]) \
      ) * (1. / dx) * (dy / 6.) \
    \
    + dx/2. * \
      ( - 1. * (  1. * q[iMin+1:iMax+2, jMin+1:jMax+2, YVEL] \
                - 1. * q[iMin+1:iMax+2, jMin-1:jMax, YVEL]) \
        + 1. * (  1. * q[iMin-1:iMax, jMin+1:jMax+2, YVEL] \
                - 1. * q[iMin-1:iMax, jMin-1:jMax, YVEL]) \
      ) * (1. / 2.) * (1. / 2.) \
    \
    + 1. * \
      ( + 1. * ( 1. * q[iMin+1:iMax+2, jMin+1:jMax+2, PRES] \
                + 4. * q[iMin+1:iMax+2, jMin:jMax+1, PRES] \
                + 1. * q[iMin+1:iMax+2, jMin-1:jMax, PRES]) \
        - 1. * ( 1. * q[iMin-1:iMax, jMin+1:jMax+2, PRES] \
                + 4. * q[iMin-1:iMax, jMin:jMax+1, PRES] \
                + 1. * q[iMin-1:iMax, jMin-1:jMax, PRES]) \
      ) * (1. / 2.) * (dy / 6. )  \
    ) 


    ### v component 

    divF[iMin:iMax+1, jMin:jMax+1, YVEL] =  \
    1. / (dx * dy) * \
    ( \
    dy/2. * \
      ( + 1. * (- 1. * q[iMin+1:iMax+2, jMin+1:jMax+2, XVEL] \
                + 1. * q[iMin+1:iMax+2, jMin-1:jMax, XVEL]) \
        - 1. * (- 1. * q[iMin-1:iMax, jMin+1:jMax+2, XVEL] \
                + 1. * q[iMin-1:iMax, jMin-1:jMax, XVEL]) \
      ) * (1. / 2.) * (1. / 2.) \
    \
    + dy/2. * \
      ( + 1. * (- 1. * q[iMin+1:iMax+2, jMin+1:jMax+2, YVEL] \
                + 2. * q[iMin+1:iMax+2, jMin:jMax+1, YVEL] \
                - 1. * q[iMin+1:iMax+2, jMin-1:jMax, YVEL]) \
        + 4. * (- 1. * q[iMin:iMax+1, jMin+1:jMax+2, YVEL] \
                + 2. * q[iMin:iMax+1, jMin:jMax+1, YVEL] \
                - 1. * q[iMin:iMax+1, jMin-1:jMax, YVEL]) \
        + 1. * (- 1. * q[iMin-1:iMax, jMin+1:jMax+2, YVEL] \
                + 2. * q[iMin-1:iMax, jMin:jMax+1, YVEL] \
                - 1. * q[iMin-1:iMax, jMin-1:jMax, YVEL]) \
      ) * (dx / 6.) * (1. / dy) \
    \
    + 1. *  \
      ( + 1. * ( 1. * q[iMin+1:iMax+2, jMin+1:jMax+2, PRES] \
                - 1. * q[iMin+1:iMax+2, jMin-1:jMax, PRES]) \
        + 4. * ( 1. * q[iMin:iMax+1, jMin+1:jMax+2, PRES] \
                - 1. * q[iMin:iMax+1, jMin-1:jMax, PRES]) \
        + 1. * ( 1. * q[iMin-1:iMax, jMin+1:jMax+2, PRES] \
                - 1. * q[iMin-1:iMax, jMin-1:jMax, PRES]) \
      ) * (dx / 6. ) * (1. / 2.) \
    )


    ### p component 

    divF[iMin:iMax+1, jMin:jMax+1, PRES] =  \
    1. / (dx * dy) * \
    ( \
    + 1. * \
      ( + 1. * ( 1. * q[iMin+1:iMax+2, jMin+1:jMax+2, XVEL] \
                + 4. * q[iMin+1:iMax+2, jMin:jMax+1, XVEL] \
                + 1. * q[iMin+1:iMax+2, jMin-1:jMax, XVEL]) \
        - 1. * ( 1. * q[iMin-1:iMax, jMin+1:jMax+2, XVEL] \
                + 4. * q[iMin-1:iMax, jMin:jMax+1, XVEL] \
                + 1. * q[iMin-1:iMax, jMin-1:jMax, XVEL]) \
      ) * (1. / 2.) * (dy / 6.)  \
    \
    + 1. * \
      ( + 1. * ( 1. * q[iMin+1:iMax+2, jMin+1:jMax+2, YVEL] \
                - 1. * q[iMin+1:iMax+2, jMin-1:jMax, YVEL]) \
        + 4. * ( 1. * q[iMin:iMax+1, jMin+1:jMax+2, YVEL] \
                - 1. * q[iMin:iMax+1, jMin-1:jMax, YVEL]) \
        + 1. * ( 1. * q[iMin-1:iMax, jMin+1:jMax+2, YVEL] \
                - 1. * q[iMin-1:iMax, jMin-1:jMax, YVEL]) \
      ) * (dx / 6. ) * (1. / 2.) \
    \
    + dx/2. * \
      ( - 1. * ( 1. * q[iMin+1:iMax+2, jMin+1:jMax+2, PRES] \
                + 4. * q[iMin+1:iMax+2, jMin:jMax+1, PRES] \
                + 1. * q[iMin+1:iMax+2, jMin-1:jMax, PRES]) \
        + 2. * ( 1. * q[iMin:iMax+1, jMin+1:jMax+2, PRES] \
                + 4. * q[iMin:iMax+1, jMin:jMax+1, PRES] \
                + 1. * q[iMin:iMax+1, jMin-1:jMax, PRES]) \
        - 1. * ( 1. * q[iMin-1:iMax, jMin+1:jMax+2, PRES] \
                + 4. * q[iMin-1:iMax, jMin:jMax+1, PRES] \
                + 1. * q[iMin-1:iMax, jMin-1:jMax, PRES]) \
      ) * (1. / dx) * (dy / 6.) \
    + dy/2. * \
      ( + 1. * (- 1. * q[iMin+1:iMax+2, jMin+1:jMax+2, PRES] \
                + 2. * q[iMin+1:iMax+2, jMin:jMax+1, PRES] \
                - 1. * q[iMin+1:iMax+2, jMin-1:jMax, PRES]) \
        + 4. * (- 1. * q[iMin:iMax+1, jMin+1:jMax+2, PRES] \
                + 2. * q[iMin:iMax+1, jMin:jMax+1, PRES] \
                - 1. * q[iMin:iMax+1, jMin-1:jMax, PRES]) \
        + 1. * (- 1. * q[iMin-1:iMax, jMin+1:jMax+2, PRES] \
                + 2. * q[iMin-1:iMax, jMin:jMax+1, PRES] \
                - 1. * q[iMin-1:iMax, jMin-1:jMax, PRES]) \
      ) * (dx / 6.) * (1. / dy) \
    )

    return divF



####################################################################################################################

#                                            MODIFS SUPG "A LA CARTE"                                              #

####################################################################################################################


@njit
def get_modif_SUPG_developped_divFlux(q, iMin, iMax, jMin, jMax, dx, dy, coeffs):
    # allocation de variables pour chaque coeff
    # u equation - u term
    uEq_uTerm_xp1, uEq_uTerm_x, uEq_uTerm_xm1 = coeffs[0, :]
    uEq_uTerm_yp1, uEq_uTerm_y, uEq_uTerm_ym1 = coeffs[1, :]

    # u equation - v term
    uEq_vTerm_xp1, uEq_vTerm_x, uEq_vTerm_xm1 = coeffs[2, :]
    uEq_vTerm_yp1, uEq_vTerm_y, uEq_vTerm_ym1 = coeffs[3, :]

    # u equation - p term
    uEq_pTerm_xp1, uEq_pTerm_x, uEq_pTerm_xm1 = coeffs[4, :]
    uEq_pTerm_yp1, uEq_pTerm_y, uEq_pTerm_ym1 = coeffs[5, :]

    # v equation - u term
    vEq_uTerm_xp1, vEq_uTerm_x, vEq_uTerm_xm1 = coeffs[6, :]
    vEq_uTerm_yp1, vEq_uTerm_y, vEq_uTerm_ym1 = coeffs[7, :]

    # v equation - v term
    vEq_vTerm_xp1, vEq_vTerm_x, vEq_vTerm_xm1 = coeffs[8, :]
    vEq_vTerm_yp1, vEq_vTerm_y, vEq_vTerm_ym1 = coeffs[9, :]

    # v equation - p term
    vEq_pTerm_xp1, vEq_pTerm_x, vEq_pTerm_xm1 = coeffs[10, :]
    vEq_pTerm_yp1, vEq_pTerm_y, vEq_pTerm_ym1 = coeffs[11, :]

    # p equation - u term
    pEq_uTerm_xp1, pEq_uTerm_x, pEq_uTerm_xm1 = coeffs[12, :]
    pEq_uTerm_yp1, pEq_uTerm_y, pEq_uTerm_ym1 = coeffs[13, :]

    # p equation - v term
    pEq_vTerm_xp1, pEq_vTerm_x, pEq_vTerm_xm1 = coeffs[14, :]
    pEq_vTerm_yp1, pEq_vTerm_y, pEq_vTerm_ym1 = coeffs[15, :]

    # p equation - p term (cas spécial avec mass et second_der)
    pEq_pTerm1_xp1, pEq_pTerm1_x, pEq_pTerm1_xm1 = coeffs[16, :]
    pEq_pTerm1_yp1, pEq_pTerm1_y, pEq_pTerm1_ym1 = coeffs[17, :]

    pEq_pTerm2_xp1, pEq_pTerm2_x, pEq_pTerm2_xm1 = coeffs[18, :]
    pEq_pTerm2_yp1, pEq_pTerm2_y, pEq_pTerm2_ym1 = coeffs[19, :]


    
    divF = np.zeros((np.shape(q)))
    
    for i in range(iMin, iMax+1):
        for j in range(jMin, jMax+1):

            # u equation
            divF[i, j, XVEL] =  \
              1. / (dx * dy) * \
              ( \
              dx/2. * \
                ( uEq_uTerm_xp1 * (uEq_uTerm_yp1 * q[i+1, j+1, XVEL] + uEq_uTerm_y * q[i+1, j, XVEL] + uEq_uTerm_ym1 * q[i+1, j-1, XVEL]) \
                + uEq_uTerm_x   * (uEq_uTerm_yp1 * q[i  , j+1, XVEL] + uEq_uTerm_y * q[i  , j, XVEL] + uEq_uTerm_ym1 * q[i  , j-1, XVEL]) \
                + uEq_uTerm_xm1 * (uEq_uTerm_yp1 * q[i-1, j+1, XVEL] + uEq_uTerm_y * q[i-1, j, XVEL] + uEq_uTerm_ym1 * q[i-1, j-1, XVEL]) \
                ) * (1. / dx) * (dy / (uEq_uTerm_yp1 + uEq_uTerm_y + uEq_uTerm_ym1)) \
              \
              + dx/2. * \
                ( uEq_vTerm_xp1 * (uEq_vTerm_yp1 * q[i+1, j+1, YVEL] + uEq_vTerm_y * q[i+1, j, YVEL] + uEq_vTerm_ym1 * q[i+1, j-1, YVEL]) \
                + uEq_vTerm_x   * (uEq_vTerm_yp1 * q[i  , j+1, YVEL] + uEq_vTerm_y * q[i  , j, YVEL] + uEq_vTerm_ym1 * q[i  , j-1, YVEL]) \
                + uEq_vTerm_xm1 * (uEq_vTerm_yp1 * q[i-1, j+1, YVEL] + uEq_vTerm_y * q[i-1, j, YVEL] + uEq_vTerm_ym1 * q[i-1, j-1, YVEL]) \
                ) \
              # + dx/2. * \
              #   ( uEq_vTerm_xp1 * (uEq_vTerm_yp1 * q[i+1, j+1, YVEL] + uEq_vTerm_ym1 * q[i+1, j-1, YVEL]) \
              #   + uEq_vTerm_xm1 * (uEq_vTerm_yp1 * q[i-1, j+1, YVEL] + uEq_vTerm_ym1 * q[i-1, j-1, YVEL]) \
              #   ) \
              + 1.* \
                ( uEq_pTerm_xp1 * (uEq_pTerm_yp1 * q[i+1, j+1, PRES] + uEq_pTerm_y * q[i+1, j, PRES] + uEq_pTerm_ym1 * q[i+1, j-1, PRES]) \
                + uEq_pTerm_x   * (uEq_pTerm_yp1 * q[i  , j+1, PRES] + uEq_pTerm_y * q[i  , j, PRES] + uEq_pTerm_ym1 * q[i  , j-1, PRES]) \
                + uEq_pTerm_xm1 * (uEq_pTerm_yp1 * q[i-1, j+1, PRES] + uEq_pTerm_y * q[i-1, j, PRES] + uEq_pTerm_ym1 * q[i-1, j-1, PRES]) \
                ) * (dy / (uEq_pTerm_yp1 + uEq_pTerm_y + uEq_pTerm_ym1)) \
              # + 1.* \
              #   ( uEq_pTerm_xp1 * (uEq_pTerm_yp1 * q[i+1, j+1, PRES] + uEq_pTerm_y * q[i+1, j, PRES] + uEq_pTerm_ym1 * q[i+1, j-1, PRES]) \
              #   + uEq_pTerm_xm1 * (uEq_pTerm_yp1 * q[i-1, j+1, PRES] + uEq_pTerm_y * q[i-1, j, PRES] + uEq_pTerm_ym1 * q[i-1, j-1, PRES]) \
              #   ) * (1. / dx) * (dy / (uEq_pTerm_yp1 + uEq_pTerm_y + uEq_pTerm_ym1)) \
              )
              


            ### v equation 

            divF[i, j, YVEL] =  \
              1. / (dx * dy) * \
              ( \
              dy/2. * \
                ( vEq_uTerm_xp1 * (vEq_uTerm_yp1 * q[i+1, j+1, XVEL] + vEq_uTerm_y * q[i+1, j, XVEL] + vEq_uTerm_ym1 * q[i+1, j-1, XVEL]) \
                + vEq_uTerm_x   * (vEq_uTerm_yp1 * q[i  , j+1, XVEL] + vEq_uTerm_y * q[i  , j, XVEL] + vEq_uTerm_ym1 * q[i  , j-1, XVEL]) \
                + vEq_uTerm_xm1 * (vEq_uTerm_yp1 * q[i-1, j+1, XVEL] + vEq_uTerm_y * q[i-1, j, XVEL] + vEq_uTerm_ym1 * q[i-1, j-1, XVEL]) \
                )
              # + dy/2. * \
              #   ( vEq_uTerm_xp1 * (vEq_uTerm_yp1 * q[i+1, j+1, XVEL] + vEq_uTerm_ym1 * q[i+1, j-1, XVEL]) \
              #   + vEq_uTerm_xm1 * (vEq_uTerm_yp1 * q[i-1, j+1, XVEL] + vEq_uTerm_ym1 * q[i-1, j-1, XVEL]) \
              #   ) \
              \
              + dy/2. * \
                ( vEq_vTerm_xp1 * (vEq_vTerm_yp1 * q[i+1, j+1, YVEL] + vEq_vTerm_y * q[i+1, j, YVEL] + vEq_vTerm_ym1 * q[i+1, j-1, YVEL]) \
                + vEq_vTerm_x   * (vEq_vTerm_yp1 * q[i  , j+1, YVEL] + vEq_vTerm_y * q[i  , j, YVEL] + vEq_vTerm_ym1 * q[i  , j-1, YVEL]) \
                + vEq_vTerm_xm1 * (vEq_vTerm_yp1 * q[i-1, j+1, YVEL] + vEq_vTerm_y * q[i-1, j, YVEL] + vEq_vTerm_ym1 * q[i-1, j-1, YVEL]) \
                ) * (1. / dy) * (dx / (vEq_vTerm_xp1 + vEq_vTerm_x + vEq_vTerm_xm1)) \
              + 1.* \
                ( vEq_pTerm_xp1 * (vEq_pTerm_yp1 * q[i+1, j+1, PRES] + vEq_pTerm_y * q[i+1, j, PRES] + vEq_pTerm_ym1 * q[i+1, j-1, PRES]) \
                + vEq_pTerm_x   * (vEq_pTerm_yp1 * q[i  , j+1, PRES] + vEq_pTerm_y * q[i  , j, PRES] + vEq_pTerm_ym1 * q[i  , j-1, PRES]) \
                + vEq_pTerm_xm1 * (vEq_pTerm_yp1 * q[i-1, j+1, PRES] + vEq_pTerm_y * q[i-1, j, PRES] + vEq_pTerm_ym1 * q[i-1, j-1, PRES]) \
                ) * (dx / (vEq_pTerm_xp1 + vEq_pTerm_x + vEq_pTerm_xm1)) \
              # + 1.* \
              #   ( vEq_pTerm_xp1 * (vEq_pTerm_yp1 * q[i+1, j+1, PRES] + vEq_pTerm_ym1 * q[i+1, j-1, PRES]) \
              #   + vEq_pTerm_x   * (vEq_pTerm_yp1 * q[i  , j+1, PRES] + vEq_pTerm_ym1 * q[i  , j-1, PRES]) \
              #   + vEq_pTerm_xm1 * (vEq_pTerm_yp1 * q[i-1, j+1, PRES] + vEq_pTerm_ym1 * q[i-1, j-1, PRES]) \
              #   ) * (1. / dx) * (dy / (vEq_pTerm_yp1 + vEq_pTerm_y + vEq_pTerm_ym1)) \
              ) 


            ### p equation 

            divF[i, j, PRES] =  \
              1. / (dx * dy) * \
              ( \
              1.* \
                ( pEq_uTerm_xp1 * (pEq_uTerm_yp1 * q[i+1, j+1, XVEL] + pEq_uTerm_y * q[i+1, j, XVEL] + pEq_uTerm_ym1 * q[i+1, j-1, XVEL]) \
                + pEq_uTerm_x   * (pEq_uTerm_yp1 * q[i  , j+1, XVEL] + pEq_uTerm_y * q[i  , j, XVEL] + pEq_uTerm_ym1 * q[i  , j-1, XVEL]) \
                + pEq_uTerm_xm1 * (pEq_uTerm_yp1 * q[i-1, j+1, XVEL] + pEq_uTerm_y * q[i-1, j, XVEL] + pEq_uTerm_ym1 * q[i-1, j-1, XVEL]) \
                ) * (dy / (pEq_uTerm_yp1 + pEq_uTerm_y + pEq_uTerm_ym1)) \
              # + 1.* \
              #   ( pEq_uTerm_xp1 * (pEq_uTerm_yp1 * q[i+1, j+1, XVEL] + pEq_uTerm_y * q[i+1, j, XVEL] + pEq_uTerm_ym1 * q[i+1, j-1, XVEL]) \
              #   + pEq_uTerm_xm1 * (pEq_uTerm_yp1 * q[i-1, j+1, XVEL] + pEq_uTerm_y * q[i-1, j, XVEL] + pEq_uTerm_ym1 * q[i-1, j-1, XVEL]) \
              #   ) * (1. / dx) * (dy / (pEq_uTerm_yp1 + pEq_uTerm_y + pEq_uTerm_ym1)) \
              + 1.* \
                ( pEq_vTerm_xp1 * (pEq_vTerm_yp1 * q[i+1, j+1, YVEL] + pEq_vTerm_y * q[i+1, j, YVEL] + pEq_vTerm_ym1 * q[i+1, j-1, YVEL]) \
                + pEq_vTerm_x   * (pEq_vTerm_yp1 * q[i  , j+1, YVEL] + pEq_vTerm_y * q[i  , j, YVEL] + pEq_vTerm_ym1 * q[i  , j-1, YVEL]) \
                + pEq_vTerm_xm1 * (pEq_vTerm_yp1 * q[i-1, j+1, YVEL] + pEq_vTerm_y * q[i-1, j, YVEL] + pEq_vTerm_ym1 * q[i-1, j-1, YVEL]) \
                ) * (dx / (pEq_vTerm_xp1 + pEq_vTerm_x + pEq_vTerm_xm1)) \
              # + 1.* \
              #   ( pEq_vTerm_xp1 * (pEq_vTerm_yp1 * q[i+1, j+1, YVEL] + pEq_vTerm_ym1 * q[i+1, j-1, YVEL]) \
              #   + pEq_vTerm_x   * (pEq_vTerm_yp1 * q[i  , j+1, YVEL] + pEq_vTerm_ym1 * q[i  , j-1, YVEL]) \
              #   + pEq_vTerm_xm1 * (pEq_vTerm_yp1 * q[i-1, j+1, YVEL] + pEq_vTerm_ym1 * q[i-1, j-1, YVEL]) \
              #   ) * (1. / dx) * (dy / (pEq_vTerm_yp1 + pEq_vTerm_y + pEq_vTerm_ym1)) \
              \
              + dx/2. * \
                ( pEq_pTerm1_xp1 * (pEq_pTerm1_yp1 * q[i+1, j+1, PRES] + pEq_pTerm1_y * q[i+1, j, PRES] + pEq_pTerm1_ym1 * q[i+1, j-1, PRES]) \
                + pEq_pTerm1_x   * (pEq_pTerm1_yp1 * q[i  , j+1, PRES] + pEq_pTerm1_y * q[i  , j, PRES] + pEq_pTerm1_ym1 * q[i  , j-1, PRES]) \
                + pEq_pTerm1_xm1 * (pEq_pTerm1_yp1 * q[i-1, j+1, PRES] + pEq_pTerm1_y * q[i-1, j, PRES] + pEq_pTerm1_ym1 * q[i-1, j-1, PRES]) \
                ) * (1. / dx ) * (dy / (pEq_pTerm1_yp1 + pEq_pTerm1_y + pEq_pTerm1_ym1)) \
              + dy/2. * \
                ( pEq_pTerm2_xp1 * (pEq_pTerm2_yp1 * q[i+1, j+1, PRES] + pEq_pTerm2_y * q[i+1, j, PRES] + pEq_pTerm2_ym1 * q[i+1, j-1, PRES]) \
                + pEq_pTerm2_x   * (pEq_pTerm2_yp1 * q[i  , j+1, PRES] + pEq_pTerm2_y * q[i  , j, PRES] + pEq_pTerm2_ym1 * q[i  , j-1, PRES]) \
                + pEq_pTerm2_xm1 * (pEq_pTerm2_yp1 * q[i-1, j+1, PRES] + pEq_pTerm2_y * q[i-1, j, PRES] + pEq_pTerm2_ym1 * q[i-1, j-1, PRES]) \
                ) * (dx / (pEq_pTerm2_xp1 + pEq_pTerm2_x + pEq_pTerm2_xm1)) * (1. / dy ) \
              )


    return divF





@njit
def get_optim_modif_SUPG_developped_divFlux(q, iMin, iMax, jMin, jMax, coeffs):
    # allocation de variables pour chaque coeff
    # u equation - u term
    uEq_uTerm_xp1, uEq_uTerm_x, uEq_uTerm_xm1 = coeffs[0]
    uEq_uTerm_yp1, uEq_uTerm_y, uEq_uTerm_ym1 = coeffs[1]

    # u equation - v term
    uEq_vTerm_xp1, uEq_vTerm_x, uEq_vTerm_xm1 = coeffs[2]
    uEq_vTerm_yp1, uEq_vTerm_y, uEq_vTerm_ym1 = coeffs[3]

    # u equation - p term
    uEq_pTerm_xp1, uEq_pTerm_x, uEq_pTerm_xm1 = coeffs[4]
    uEq_pTerm_yp1, uEq_pTerm_y, uEq_pTerm_ym1 = coeffs[5]

    # v equation - u term
    vEq_uTerm_xp1, vEq_uTerm_x, vEq_uTerm_xm1 = coeffs[6]
    vEq_uTerm_yp1, vEq_uTerm_y, vEq_uTerm_ym1 = coeffs[7]

    # v equation - v term
    vEq_vTerm_xp1, vEq_vTerm_x, vEq_vTerm_xm1 = coeffs[8]
    vEq_vTerm_yp1, vEq_vTerm_y, vEq_vTerm_ym1 = coeffs[9]

    # v equation - p term
    vEq_pTerm_xp1, vEq_pTerm_x, vEq_pTerm_xm1 = coeffs[10]
    vEq_pTerm_yp1, vEq_pTerm_y, vEq_pTerm_ym1 = coeffs[11]

    # p equation - u term
    pEq_uTerm_xp1, pEq_uTerm_x, pEq_uTerm_xm1 = coeffs[12]
    pEq_uTerm_yp1, pEq_uTerm_y, pEq_uTerm_ym1 = coeffs[13]

    # p equation - v term
    pEq_vTerm_xp1, pEq_vTerm_x, pEq_vTerm_xm1 = coeffs[14]
    pEq_vTerm_yp1, pEq_vTerm_y, pEq_vTerm_ym1 = coeffs[15]

    # p equation - p term (cas spécial avec mass et second_der)
    pEq_pTerm1_xp1, pEq_pTerm1_x, pEq_pTerm1_xm1 = coeffs[16]
    pEq_pTerm1_yp1, pEq_pTerm1_y, pEq_pTerm1_ym1 = coeffs[17]

    pEq_pTerm2_xp1, pEq_pTerm2_x, pEq_pTerm2_xm1 = coeffs[18]
    pEq_pTerm2_yp1, pEq_pTerm2_y, pEq_pTerm2_ym1 = coeffs[19]


    
    divF = np.zeros((np.shape(q)))

    shape = np.shape(q)[:-1]
    uEq_uTerm_yOp, uEq_vTerm_yOp, uEq_pTerm_yOp, vEq_uTerm_yOp, vEq_vTerm_yOp, vEq_pTerm_yOp, \
      pEq_uTerm_yOp, pEq_vTerm_yOp, pEq_pTerm1_yOp, pEq_pTerm2_yOp = np.zeros(((10, ) + shape))


    # COMPUTATIONS OF THE Y OPERATORS ON THE STENCIL iMin-1:iMax+1 x jMin:jMax
    for i in range(iMin-1, iMax+3):
        for j in range(jMin, jMax+2):
            # U equation
            uEq_uTerm_yOp[i, j] = uEq_uTerm_yp1 * q[i, j+1, XVEL] + uEq_uTerm_y * q[i, j, XVEL] + uEq_uTerm_ym1 * q[i, j-1, XVEL]
            uEq_vTerm_yOp[i, j] = uEq_vTerm_yp1 * q[i, j+1, YVEL] + uEq_vTerm_y * q[i, j, YVEL] + uEq_vTerm_ym1 * q[i, j-1, YVEL]
            uEq_pTerm_yOp[i, j] = uEq_pTerm_yp1 * q[i, j+1, PRES] + uEq_pTerm_y * q[i, j, PRES] + uEq_pTerm_ym1 * q[i, j-1, PRES]


            # V equation
            vEq_uTerm_yOp[i, j] = vEq_uTerm_yp1 * q[i, j+1, XVEL] + vEq_uTerm_y * q[i, j, XVEL] + vEq_uTerm_ym1 * q[i, j-1, XVEL]
            vEq_vTerm_yOp[i, j] = vEq_vTerm_yp1 * q[i, j+1, YVEL] + vEq_vTerm_y * q[i, j, YVEL] + vEq_vTerm_ym1 * q[i, j-1, YVEL]
            vEq_pTerm_yOp[i, j] = vEq_pTerm_yp1 * q[i, j+1, PRES] + vEq_pTerm_y * q[i, j, PRES] + vEq_pTerm_ym1 * q[i, j-1, PRES]


            # P equation
            pEq_uTerm_yOp[i, j] = pEq_uTerm_yp1 * q[i, j+1, XVEL] + pEq_uTerm_y * q[i, j, XVEL] + pEq_uTerm_ym1 * q[i, j-1, XVEL]
            pEq_vTerm_yOp[i, j] = pEq_vTerm_yp1 * q[i, j+1, YVEL] + pEq_vTerm_y * q[i, j, YVEL] + pEq_vTerm_ym1 * q[i, j-1, YVEL]
            pEq_pTerm1_yOp[i, j] = pEq_pTerm1_yp1 * q[i, j+1, PRES] + pEq_pTerm1_y * q[i, j, PRES] + pEq_pTerm1_ym1 * q[i, j-1, PRES]
            pEq_pTerm2_yOp[i, j] = pEq_pTerm2_yp1 * q[i, j+1, PRES] + pEq_pTerm2_y * q[i, j, PRES] + pEq_pTerm2_ym1 * q[i, j-1, PRES]



    # COMPLETING INTO FULL TENSOR OPERATORS + ASSEMBLING
    for i in range(iMin, iMax+2):
        for j in range(jMin, jMax+2):
            # U equation
            uEq_uTerm_ij = uEq_uTerm_xp1 * uEq_uTerm_yOp[i+1, j] + uEq_uTerm_x * uEq_uTerm_yOp[i, j] + uEq_uTerm_xm1 * uEq_uTerm_yOp[i-1, j]
            uEq_vTerm_ij = uEq_vTerm_xp1 * uEq_vTerm_yOp[i+1, j] + uEq_vTerm_x * uEq_vTerm_yOp[i, j] + uEq_vTerm_xm1 * uEq_vTerm_yOp[i-1, j]
            uEq_pTerm_ij = uEq_pTerm_xp1 * uEq_pTerm_yOp[i+1, j] + uEq_pTerm_x * uEq_pTerm_yOp[i, j] + uEq_pTerm_xm1 * uEq_pTerm_yOp[i-1, j]
            divF[i, j, XVEL] = 0.5 * uEq_uTerm_ij + 0.5 * uEq_vTerm_ij + uEq_pTerm_ij


            # V equation
            vEq_uTerm_ij = vEq_uTerm_xp1 * vEq_uTerm_yOp[i+1, j] + vEq_uTerm_x * vEq_uTerm_yOp[i, j] + vEq_uTerm_xm1 * vEq_uTerm_yOp[i-1, j]
            vEq_vTerm_ij = vEq_vTerm_xp1 * vEq_vTerm_yOp[i+1, j] + vEq_vTerm_x * vEq_vTerm_yOp[i, j] + vEq_vTerm_xm1 * vEq_vTerm_yOp[i-1, j]
            vEq_pTerm_ij = vEq_pTerm_xp1 * vEq_pTerm_yOp[i+1, j] + vEq_pTerm_x * vEq_pTerm_yOp[i, j] + vEq_pTerm_xm1 * vEq_pTerm_yOp[i-1, j]
            divF[i, j, YVEL] = 0.5 * vEq_uTerm_ij + 0.5 * vEq_vTerm_ij + vEq_pTerm_ij

            # P equation
            pEq_uTerm_ij = pEq_uTerm_xp1 * pEq_uTerm_yOp[i+1, j] + pEq_uTerm_x * pEq_uTerm_yOp[i, j] + pEq_uTerm_xm1 * pEq_uTerm_yOp[i-1, j]
            pEq_vTerm_ij = pEq_vTerm_xp1 * pEq_vTerm_yOp[i+1, j] + pEq_vTerm_x * pEq_vTerm_yOp[i, j] + pEq_vTerm_xm1 * pEq_vTerm_yOp[i-1, j]
            pEq_pTerm1_ij = pEq_pTerm1_xp1 * pEq_pTerm1_yOp[i+1, j] + pEq_pTerm1_x * pEq_pTerm1_yOp[i, j] + pEq_pTerm1_xm1 * pEq_pTerm1_yOp[i-1, j]
            pEq_pTerm2_ij = pEq_pTerm2_xp1 * pEq_pTerm2_yOp[i+1, j] + pEq_pTerm2_x * pEq_pTerm2_yOp[i, j] + pEq_pTerm2_xm1 * pEq_pTerm2_yOp[i-1, j]
            divF[i, j, PRES] = pEq_uTerm_ij + pEq_vTerm_ij + 0.5 * pEq_pTerm1_ij + 0.5 * pEq_pTerm2_ij

    return divF





@njit
def get_optim_modif_SUPG_developped_divFlux_AND_physical_Terms(q, iMin, iMax, jMin, jMax, coeffs):
    # allocation de variables pour chaque coeff
    # u equation - u term
    uEq_uTerm_xp1, uEq_uTerm_x, uEq_uTerm_xm1 = coeffs[0]
    uEq_uTerm_yp1, uEq_uTerm_y, uEq_uTerm_ym1 = coeffs[1]

    # u equation - v term
    uEq_vTerm_xp1, uEq_vTerm_x, uEq_vTerm_xm1 = coeffs[2]
    uEq_vTerm_yp1, uEq_vTerm_y, uEq_vTerm_ym1 = coeffs[3]

    # u equation - p term
    uEq_pTerm_xp1, uEq_pTerm_x, uEq_pTerm_xm1 = coeffs[4]
    uEq_pTerm_yp1, uEq_pTerm_y, uEq_pTerm_ym1 = coeffs[5]

    # v equation - u term
    vEq_uTerm_xp1, vEq_uTerm_x, vEq_uTerm_xm1 = coeffs[6]
    vEq_uTerm_yp1, vEq_uTerm_y, vEq_uTerm_ym1 = coeffs[7]

    # v equation - v term
    vEq_vTerm_xp1, vEq_vTerm_x, vEq_vTerm_xm1 = coeffs[8]
    vEq_vTerm_yp1, vEq_vTerm_y, vEq_vTerm_ym1 = coeffs[9]

    # v equation - p term
    vEq_pTerm_xp1, vEq_pTerm_x, vEq_pTerm_xm1 = coeffs[10]
    vEq_pTerm_yp1, vEq_pTerm_y, vEq_pTerm_ym1 = coeffs[11]

    # p equation - u term
    pEq_uTerm_xp1, pEq_uTerm_x, pEq_uTerm_xm1 = coeffs[12]
    pEq_uTerm_yp1, pEq_uTerm_y, pEq_uTerm_ym1 = coeffs[13]

    # p equation - v term
    pEq_vTerm_xp1, pEq_vTerm_x, pEq_vTerm_xm1 = coeffs[14]
    pEq_vTerm_yp1, pEq_vTerm_y, pEq_vTerm_ym1 = coeffs[15]

    # p equation - p term (cas spécial avec mass et second_der)
    pEq_pTerm1_xp1, pEq_pTerm1_x, pEq_pTerm1_xm1 = coeffs[16]
    pEq_pTerm1_yp1, pEq_pTerm1_y, pEq_pTerm1_ym1 = coeffs[17]

    pEq_pTerm2_xp1, pEq_pTerm2_x, pEq_pTerm2_xm1 = coeffs[18]
    pEq_pTerm2_yp1, pEq_pTerm2_y, pEq_pTerm2_ym1 = coeffs[19]


    
    divF, physicalTerms = np.zeros((2, ) + (np.shape(q)))

    shape = np.shape(q)[:-1]
    uEq_uTerm_yOp, uEq_vTerm_yOp, uEq_pTerm_yOp, vEq_uTerm_yOp, vEq_vTerm_yOp, vEq_pTerm_yOp, \
      pEq_uTerm_yOp, pEq_vTerm_yOp, pEq_pTerm1_yOp, pEq_pTerm2_yOp = np.zeros(((10, ) + shape))


    # COMPUTATIONS OF THE Y OPERATORS ON THE STENCIL iMin-1:iMax+1 x jMin:jMax
    for i in range(iMin-1, iMax+3):
        for j in range(jMin, jMax+2):
            # U equation
            uEq_uTerm_yOp[i, j] = uEq_uTerm_yp1 * q[i, j+1, XVEL] + uEq_uTerm_y * q[i, j, XVEL] + uEq_uTerm_ym1 * q[i, j-1, XVEL]
            uEq_vTerm_yOp[i, j] = uEq_vTerm_yp1 * q[i, j+1, YVEL] + uEq_vTerm_y * q[i, j, YVEL] + uEq_vTerm_ym1 * q[i, j-1, YVEL]
            uEq_pTerm_yOp[i, j] = uEq_pTerm_yp1 * q[i, j+1, PRES] + uEq_pTerm_y * q[i, j, PRES] + uEq_pTerm_ym1 * q[i, j-1, PRES]


            # V equation
            vEq_uTerm_yOp[i, j] = vEq_uTerm_yp1 * q[i, j+1, XVEL] + vEq_uTerm_y * q[i, j, XVEL] + vEq_uTerm_ym1 * q[i, j-1, XVEL]
            vEq_vTerm_yOp[i, j] = vEq_vTerm_yp1 * q[i, j+1, YVEL] + vEq_vTerm_y * q[i, j, YVEL] + vEq_vTerm_ym1 * q[i, j-1, YVEL]
            vEq_pTerm_yOp[i, j] = vEq_pTerm_yp1 * q[i, j+1, PRES] + vEq_pTerm_y * q[i, j, PRES] + vEq_pTerm_ym1 * q[i, j-1, PRES]


            # P equation
            pEq_uTerm_yOp[i, j] = pEq_uTerm_yp1 * q[i, j+1, XVEL] + pEq_uTerm_y * q[i, j, XVEL] + pEq_uTerm_ym1 * q[i, j-1, XVEL]
            pEq_vTerm_yOp[i, j] = pEq_vTerm_yp1 * q[i, j+1, YVEL] + pEq_vTerm_y * q[i, j, YVEL] + pEq_vTerm_ym1 * q[i, j-1, YVEL]
            pEq_pTerm1_yOp[i, j] = pEq_pTerm1_yp1 * q[i, j+1, PRES] + pEq_pTerm1_y * q[i, j, PRES] + pEq_pTerm1_ym1 * q[i, j-1, PRES]
            pEq_pTerm2_yOp[i, j] = pEq_pTerm2_yp1 * q[i, j+1, PRES] + pEq_pTerm2_y * q[i, j, PRES] + pEq_pTerm2_ym1 * q[i, j-1, PRES]



    # COMPLETING INTO FULL TENSOR OPERATORS + ASSEMBLING
    for i in range(iMin, iMax+2):
        for j in range(jMin, jMax+2):
            # U equation
            uEq_uTerm_ij = uEq_uTerm_xp1 * uEq_uTerm_yOp[i+1, j] + uEq_uTerm_x * uEq_uTerm_yOp[i, j] + uEq_uTerm_xm1 * uEq_uTerm_yOp[i-1, j]
            uEq_vTerm_ij = uEq_vTerm_xp1 * uEq_vTerm_yOp[i+1, j] + uEq_vTerm_x * uEq_vTerm_yOp[i, j] + uEq_vTerm_xm1 * uEq_vTerm_yOp[i-1, j]
            uEq_pTerm_ij = uEq_pTerm_xp1 * uEq_pTerm_yOp[i+1, j] + uEq_pTerm_x * uEq_pTerm_yOp[i, j] + uEq_pTerm_xm1 * uEq_pTerm_yOp[i-1, j]
            divF[i, j, XVEL] = 0.5 * uEq_uTerm_ij + 0.5 * uEq_vTerm_ij + uEq_pTerm_ij
            physicalTerms[i, j, XVEL] = uEq_pTerm_ij     # dx_p


            # V equation
            vEq_uTerm_ij = vEq_uTerm_xp1 * vEq_uTerm_yOp[i+1, j] + vEq_uTerm_x * vEq_uTerm_yOp[i, j] + vEq_uTerm_xm1 * vEq_uTerm_yOp[i-1, j]
            vEq_vTerm_ij = vEq_vTerm_xp1 * vEq_vTerm_yOp[i+1, j] + vEq_vTerm_x * vEq_vTerm_yOp[i, j] + vEq_vTerm_xm1 * vEq_vTerm_yOp[i-1, j]
            vEq_pTerm_ij = vEq_pTerm_xp1 * vEq_pTerm_yOp[i+1, j] + vEq_pTerm_x * vEq_pTerm_yOp[i, j] + vEq_pTerm_xm1 * vEq_pTerm_yOp[i-1, j]
            divF[i, j, YVEL] = 0.5 * vEq_uTerm_ij + 0.5 * vEq_vTerm_ij + vEq_pTerm_ij
            physicalTerms[i, j, YVEL] = vEq_pTerm_ij     # dy_p

            # P equation
            pEq_uTerm_ij = pEq_uTerm_xp1 * pEq_uTerm_yOp[i+1, j] + pEq_uTerm_x * pEq_uTerm_yOp[i, j] + pEq_uTerm_xm1 * pEq_uTerm_yOp[i-1, j]
            pEq_vTerm_ij = pEq_vTerm_xp1 * pEq_vTerm_yOp[i+1, j] + pEq_vTerm_x * pEq_vTerm_yOp[i, j] + pEq_vTerm_xm1 * pEq_vTerm_yOp[i-1, j]
            pEq_pTerm1_ij = pEq_pTerm1_xp1 * pEq_pTerm1_yOp[i+1, j] + pEq_pTerm1_x * pEq_pTerm1_yOp[i, j] + pEq_pTerm1_xm1 * pEq_pTerm1_yOp[i-1, j]
            pEq_pTerm2_ij = pEq_pTerm2_xp1 * pEq_pTerm2_yOp[i+1, j] + pEq_pTerm2_x * pEq_pTerm2_yOp[i, j] + pEq_pTerm2_xm1 * pEq_pTerm2_yOp[i-1, j]
            divF[i, j, PRES] = pEq_uTerm_ij + pEq_vTerm_ij + 0.5 * pEq_pTerm1_ij + 0.5 * pEq_pTerm2_ij
            physicalTerms[i, j, PRES] = pEq_uTerm_ij + pEq_vTerm_ij     # div U

    return divF, physicalTerms





@njit
def get_optim_modif_SUPG_physical_Terms(q, iMin, iMax, jMin, jMax, coeffs):
    # allocation de variables pour chaque coeff
    # u equation - p term
    uEq_pTerm_xp1, uEq_pTerm_x, uEq_pTerm_xm1 = coeffs[4]
    uEq_pTerm_yp1, uEq_pTerm_y, uEq_pTerm_ym1 = coeffs[5]

    # v equation - p term
    vEq_pTerm_xp1, vEq_pTerm_x, vEq_pTerm_xm1 = coeffs[10]
    vEq_pTerm_yp1, vEq_pTerm_y, vEq_pTerm_ym1 = coeffs[11]

    # p equation - u term
    pEq_uTerm_xp1, pEq_uTerm_x, pEq_uTerm_xm1 = coeffs[12]
    pEq_uTerm_yp1, pEq_uTerm_y, pEq_uTerm_ym1 = coeffs[13]

    # p equation - v term
    pEq_vTerm_xp1, pEq_vTerm_x, pEq_vTerm_xm1 = coeffs[14]
    pEq_vTerm_yp1, pEq_vTerm_y, pEq_vTerm_ym1 = coeffs[15]

    
    physicalTerms = np.zeros((np.shape(q)))

    shape = np.shape(q)[:-1]
    uEq_pTerm_yOp, vEq_pTerm_yOp, pEq_uTerm_yOp, pEq_vTerm_yOp = np.zeros(((4, ) + shape))


    # COMPUTATIONS OF THE Y OPERATORS ON THE STENCIL iMin-1:iMax+1 x jMin:jMax
    for i in range(iMin-1, iMax+3):
        for j in range(jMin, jMax+2):
            # U equation
            uEq_pTerm_yOp[i, j] = uEq_pTerm_yp1 * q[i, j+1, PRES] + uEq_pTerm_y * q[i, j, PRES] + uEq_pTerm_ym1 * q[i, j-1, PRES]


            # V equation
            vEq_pTerm_yOp[i, j] = vEq_pTerm_yp1 * q[i, j+1, PRES] + vEq_pTerm_y * q[i, j, PRES] + vEq_pTerm_ym1 * q[i, j-1, PRES]


            # P equation
            pEq_uTerm_yOp[i, j] = pEq_uTerm_yp1 * q[i, j+1, XVEL] + pEq_uTerm_y * q[i, j, XVEL] + pEq_uTerm_ym1 * q[i, j-1, XVEL]
            pEq_vTerm_yOp[i, j] = pEq_vTerm_yp1 * q[i, j+1, YVEL] + pEq_vTerm_y * q[i, j, YVEL] + pEq_vTerm_ym1 * q[i, j-1, YVEL]
            


    # COMPLETING INTO FULL TENSOR OPERATORS + ASSEMBLING
    for i in range(iMin, iMax+2):
        for j in range(jMin, jMax+2):
            # U equation
            uEq_pTerm_ij = uEq_pTerm_xp1 * uEq_pTerm_yOp[i+1, j] + uEq_pTerm_x * uEq_pTerm_yOp[i, j] + uEq_pTerm_xm1 * uEq_pTerm_yOp[i-1, j]
            physicalTerms[i, j, XVEL] = uEq_pTerm_ij     # dx_p


            # V equation
            vEq_pTerm_ij = vEq_pTerm_xp1 * vEq_pTerm_yOp[i+1, j] + vEq_pTerm_x * vEq_pTerm_yOp[i, j] + vEq_pTerm_xm1 * vEq_pTerm_yOp[i-1, j]
            physicalTerms[i, j, YVEL] = vEq_pTerm_ij     # dy_p

            # P equation
            pEq_uTerm_ij = pEq_uTerm_xp1 * pEq_uTerm_yOp[i+1, j] + pEq_uTerm_x * pEq_uTerm_yOp[i, j] + pEq_uTerm_xm1 * pEq_uTerm_yOp[i-1, j]
            pEq_vTerm_ij = pEq_vTerm_xp1 * pEq_vTerm_yOp[i+1, j] + pEq_vTerm_x * pEq_vTerm_yOp[i, j] + pEq_vTerm_xm1 * pEq_vTerm_yOp[i-1, j]
            physicalTerms[i, j, PRES] = pEq_uTerm_ij + pEq_vTerm_ij     # div U

    return physicalTerms






def getApproxDivFlux(q, grid, iMin, iMax, jMin, jMax, dx, dy, schemeChoice, operatorsCoeff):
    if schemeChoice == 1 :
        return get_UPWIND_divFlux(q, grid)
    if schemeChoice == 2 :
        return get_SUPG_developped_divFlux(q, grid)
    if schemeChoice == 3 :
        return get_modif_SUPG_developped_divFlux(q, iMin, iMax, jMin, jMax, dx, dy, operatorsCoeff)
    if schemeChoice == 4 :
        return get_optim_modif_SUPG_developped_divFlux(q, iMin, iMax, jMin, jMax, operatorsCoeff)
    if schemeChoice == -1 :
        # return get_SUPG_developped_divFlux(q, grid)
        return get_modif_SUPG_developped_divFlux(q, iMin, iMax, jMin, jMax, dx, dy, operatorsCoeff)
        # return get_optim_modif_SUPG_developped_divFlux(q, iMin, iMax, jMin, jMax, operatorsCoeff)
    


def getApproxDivFluxAndPhysicalTerms(q, grid, iMin, iMax, jMin, jMax, dx, dy, schemeChoice, operatorsCoeff):
    if schemeChoice == 4 :
        return get_optim_modif_SUPG_developped_divFlux_AND_physical_Terms(q, iMin, iMax, jMin, jMax, operatorsCoeff)

    


# Les coefficients sont structurés de la façon suivante :
# [[uEq_uTerm_x], [uEq_uTerm_y], [uEq_vTerm_x], ...]
def extract_operators(operators):
    all_equations_except_p = ["u_equation", "v_equation"]
    all_terms      = ["u_term", "v_term", "p_term"]
    all_terms_except_p      = ["u_term", "v_term"]

    # shape : 10 opérateurs tensoriels en tout : 3 pour l'eq en u, 3 pour v, et 1 + 1 + 2 pour p (Dxx My et Mx Dyy !!!)
    # Structure des coeffs
    # 3+3, 3+3, 3+3
    # 3+3, 3+3, 3+3
    # 3+3, 3+3, (3+3, 3+3)
    # ce qui fait le double en coefficient : 1 op tensoriel = 1 op en x + 1 op en y
    coeffs = np.zeros((20, 3), dtype=np.float64)

    # tous les termes ont la même structure simple sauf pEq_pTerm
    # on commence par les equations en u et v
    for i, eq in enumerate(all_equations_except_p):
        for j, term in enumerate(all_terms):
            coeffs[6 * i + 2 * j, :] = operators[eq][term]["x"]
            coeffs[6 * i + 2 * j + 1, :] = operators[eq][term]["y"]

    # on regarde ensuite les termes en u et v de l'equation en p
    for j, term in enumerate(all_terms_except_p):
      coeffs[12 + 2 * j, :] = operators["p_equation"][term]["x"]
      coeffs[12 + 2 * j + 1, :] = operators["p_equation"][term]["y"]

    # on termine par les terms en p de l'équation en p :
    coeffs[16, :] = operators["p_equation"]["p_term"]["x_second_der"]["x"]
    coeffs[17, :] = operators["p_equation"]["p_term"]["x_second_der"]["y"]
    coeffs[18, :] = operators["p_equation"]["p_term"]["y_second_der"]["x"]
    coeffs[19, :] = operators["p_equation"]["p_term"]["y_second_der"]["y"]

    return coeffs



# Les coefficients sont structurés de la façon suivante :
# [[uEq_uTerm_x], [uEq_uTerm_y], [uEq_vTerm_x], ...]
def extract_operators_improved(dx, dy):
    coeffs = np.zeros((20, 3), dtype=np.float64)

    # U EQUATION
    ### uEq_uTerm : derivée seconde en x et masse en y
    coeffs[0, :] = np.array([-1., 2., -1.]) / dx
    coeffs[1, :] = np.array([1., 4., 1.]) / 6.
    # coeffs[1, :] = np.array([1., 2., 1.]) / 4.

    ### uEq_vTerm : derivées simples mais diffusion par dx
    coeffs[2, :] = np.array([-1., 0, 1.]) / 2.
    coeffs[3, :] = np.array([1., 0, -1.]) / 2. / dy

    ### uEq_pTerm : derivée simple en x et masse en y
    coeffs[4, :] = np.array([1., 0, -1.]) / 2. / dx
    coeffs[5, :] = np.array([1., 4., 1.]) / 6.



    # V EQUATION
    ### vEq_uTerm : derivées simples
    coeffs[6, :] = np.array([1., 0, -1.]) / 2. / dx
    coeffs[7, :] = np.array([-1., 0, 1.]) / 2.

    ### vEq_vTerm : masse en x et derivée seconde en y
    coeffs[8, :] = np.array([1., 4., 1.]) /  6.
    # coeffs[8, :] = np.array([1., 2., 1.]) / 4.
    coeffs[9, :] = np.array([-1., 2., -1.]) / dy

    ### vEq_pTerm : masse en x et derivée simple en y
    coeffs[10, :] = np.array([1., 4., 1.]) / 6.
    coeffs[11, :] = np.array([1., 0, -1.]) / 2. / dy



    # P EQUATION
    ### pEq_uTerm : derivée simple en x et masse en y
    coeffs[12, :] = np.array([1., 0, -1.]) / 2. / dx
    coeffs[13, :] = np.array([1., 4., 1.]) / 6.
    # coeffs[13, :] = np.array([1., 2., 1.]) / 4.

    ### pEq_vTerm : masse en x et derivée simple en y
    coeffs[14, :] = np.array([1., 4., 1.]) / 6.
    # coeffs[14, :] = np.array([1., 2., 1.]) / 4.
    coeffs[15, :] = np.array([1., 0, -1.]) / 2. / dy

    ### pEq_pTerms
    coeffs[16, :] = np.array([-1., 2., -1.]) / dx
    coeffs[17, :] = np.array([1., 4., 1.]) / 6.

    coeffs[18, :] = np.array([1., 4., 1.]) / 6.
    coeffs[19, :] = np.array([-1., 2., -1.]) / dy

    return coeffs



####################################################################################################################

#                                                  HIGHER ORDER                                                    #

####################################################################################################################





@njit
def get_evaluation_of_arbitrar_order_SUPG_weighted_evolution_operator(q, iMin, iMax, jMin, jMax, spacePolynOrder, evolCoeffs):
    # allocation de variables pour chaque coeff
    # u equation - u term
    uEq_uTerm_xp1, uEq_uTerm_x, uEq_uTerm_xm1 = evolCoeffs[0]
    uEq_uTerm_yp1, uEq_uTerm_y, uEq_uTerm_ym1 = evolCoeffs[1]

    # u equation - v term
    uEq_vTerm_xp1, uEq_vTerm_x, uEq_vTerm_xm1 = evolCoeffs[2]
    uEq_vTerm_yp1, uEq_vTerm_y, uEq_vTerm_ym1 = evolCoeffs[3]

    # u equation - p term
    uEq_pTerm_xp1, uEq_pTerm_x, uEq_pTerm_xm1 = evolCoeffs[4]
    uEq_pTerm_yp1, uEq_pTerm_y, uEq_pTerm_ym1 = evolCoeffs[5]

    # v equation - u term
    vEq_uTerm_xp1, vEq_uTerm_x, vEq_uTerm_xm1 = evolCoeffs[6]
    vEq_uTerm_yp1, vEq_uTerm_y, vEq_uTerm_ym1 = evolCoeffs[7]

    # v equation - v term
    vEq_vTerm_xp1, vEq_vTerm_x, vEq_vTerm_xm1 = evolCoeffs[8]
    vEq_vTerm_yp1, vEq_vTerm_y, vEq_vTerm_ym1 = evolCoeffs[9]

    # v equation - p term
    vEq_pTerm_xp1, vEq_pTerm_x, vEq_pTerm_xm1 = evolCoeffs[10]
    vEq_pTerm_yp1, vEq_pTerm_y, vEq_pTerm_ym1 = evolCoeffs[11]

    # p equation - u term
    pEq_uTerm_xp1, pEq_uTerm_x, pEq_uTerm_xm1 = evolCoeffs[12]
    pEq_uTerm_yp1, pEq_uTerm_y, pEq_uTerm_ym1 = evolCoeffs[13]

    # p equation - v term
    pEq_vTerm_xp1, pEq_vTerm_x, pEq_vTerm_xm1 = evolCoeffs[14]
    pEq_vTerm_yp1, pEq_vTerm_y, pEq_vTerm_ym1 = evolCoeffs[15]

    # p equation - p term (cas spécial avec mass et second_der)
    pEq_pTerm1_xp1, pEq_pTerm1_x, pEq_pTerm1_xm1 = evolCoeffs[16]
    pEq_pTerm1_yp1, pEq_pTerm1_y, pEq_pTerm1_ym1 = evolCoeffs[17]

    pEq_pTerm2_xp1, pEq_pTerm2_x, pEq_pTerm2_xm1 = evolCoeffs[18]
    pEq_pTerm2_yp1, pEq_pTerm2_y, pEq_pTerm2_ym1 = evolCoeffs[19]


    # print("="*30, "\n"*2)
    # print(" "*14, "Test", "\n"*2)
    # print("="*30, "\n"*2)


    
    divF = np.zeros((np.shape(q)))
    # INTERMEDIATE QUANTITIES
    shape = np.shape(q)[:-1]
    uEq_uTerm_yOp, uEq_vTerm_yOp, uEq_pTerm_yOp, vEq_uTerm_yOp, vEq_vTerm_yOp, vEq_pTerm_yOp, \
      pEq_uTerm_yOp, pEq_vTerm_yOp, pEq_pTerm1_yOp, pEq_pTerm2_yOp = np.zeros(((10, ) + shape))


    # COMPUTATIONS OF THE Y OPERATORS ON THE STENCIL iMin-1:iMax+1 x jMin:jMax
    for i in range(iMin-1, iMax+2):
      for j in range(jMin, jMax+1):
        for k in range(spacePolynOrder): # compute qtties for all dofs
          for l in range(spacePolynOrder): # compute qtties for all dofs
            # U equation
            uEq_uTerm_yOp[i, j, k, l] = uEq_uTerm_yp1[l, 0] * q[i, j+1, k, 0, XVEL] + uEq_uTerm_y[l, 0] * q[i, j, k, 0, XVEL] + uEq_uTerm_ym1[l, 0] * q[i, j-1, k, 0, XVEL]
            uEq_vTerm_yOp[i, j, k, l] = uEq_vTerm_yp1[l, 0] * q[i, j+1, k, 0, YVEL] + uEq_vTerm_y[l, 0] * q[i, j, k, 0, YVEL] + uEq_vTerm_ym1[l, 0] * q[i, j-1, k, 0, YVEL]
            uEq_pTerm_yOp[i, j, k, l] = uEq_pTerm_yp1[l, 0] * q[i, j+1, k, 0, PRES] + uEq_pTerm_y[l, 0] * q[i, j, k, 0, PRES] + uEq_pTerm_ym1[l, 0] * q[i, j-1, k, 0, PRES]


            # V equation
            vEq_uTerm_yOp[i, j, k, l] = vEq_uTerm_yp1[l, 0] * q[i, j+1, k, 0, XVEL] + vEq_uTerm_y[l, 0] * q[i, j, k, 0, XVEL] + vEq_uTerm_ym1[l, 0] * q[i, j-1, k, 0, XVEL]
            vEq_vTerm_yOp[i, j, k, l] = vEq_vTerm_yp1[l, 0] * q[i, j+1, k, 0, YVEL] + vEq_vTerm_y[l, 0] * q[i, j, k, 0, YVEL] + vEq_vTerm_ym1[l, 0] * q[i, j-1, k, 0, YVEL]
            vEq_pTerm_yOp[i, j, k, l] = vEq_pTerm_yp1[l, 0] * q[i, j+1, k, 0, PRES] + vEq_pTerm_y[l, 0] * q[i, j, k, 0, PRES] + vEq_pTerm_ym1[l, 0] * q[i, j-1, k, 0, PRES]


            # P equation
            pEq_uTerm_yOp[i, j, k, l] = pEq_uTerm_yp1[l, 0] * q[i, j+1, k, 0, XVEL] + pEq_uTerm_y[l, 0] * q[i, j, k, 0, XVEL] + pEq_uTerm_ym1[l, 0] * q[i, j-1, k, 0, XVEL]
            pEq_vTerm_yOp[i, j, k, l] = pEq_vTerm_yp1[l, 0] * q[i, j+1, k, 0, YVEL] + pEq_vTerm_y[l, 0] * q[i, j, k, 0, YVEL] + pEq_vTerm_ym1[l, 0] * q[i, j-1, k, 0, YVEL]
            pEq_pTerm1_yOp[i, j, k, l] = pEq_pTerm1_yp1[l, 0] * q[i, j+1, k, 0, PRES] + pEq_pTerm1_y[l, 0] * q[i, j, k, 0, PRES] + pEq_pTerm1_ym1[l, 0] * q[i, j-1, k, 0, PRES]
            pEq_pTerm2_yOp[i, j, k, l] = pEq_pTerm2_yp1[l, 0] * q[i, j+1, k, 0, PRES] + pEq_pTerm2_y[l, 0] * q[i, j, k, 0, PRES] + pEq_pTerm2_ym1[l, 0] * q[i, j-1, k, 0, PRES]

            for p in range(1, spacePolynOrder): 
              # U equation
              uEq_uTerm_yOp[i, j, k, l] += uEq_uTerm_yp1[l, p] * q[i, j+1, k, p, XVEL] + uEq_uTerm_y[l, p] * q[i, j, k, p, XVEL] + uEq_uTerm_ym1[l, p] * q[i, j-1, k, p, XVEL]
              uEq_vTerm_yOp[i, j, k, l] += uEq_vTerm_yp1[l, p] * q[i, j+1, k, p, YVEL] + uEq_vTerm_y[l, p] * q[i, j, k, p, YVEL] + uEq_vTerm_ym1[l, p] * q[i, j-1, k, p, YVEL]
              uEq_pTerm_yOp[i, j, k, l] += uEq_pTerm_yp1[l, p] * q[i, j+1, k, p, PRES] + uEq_pTerm_y[l, p] * q[i, j, k, p, PRES] + uEq_pTerm_ym1[l, p] * q[i, j-1, k, p, PRES]

              # V equation
              vEq_uTerm_yOp[i, j, k, l] += vEq_uTerm_yp1[l, p] * q[i, j+1, k, p, XVEL] + vEq_uTerm_y[l, p] * q[i, j, k, p, XVEL] + vEq_uTerm_ym1[l, p] * q[i, j-1, k, p, XVEL]
              vEq_vTerm_yOp[i, j, k, l] += vEq_vTerm_yp1[l, p] * q[i, j+1, k, p, YVEL] + vEq_vTerm_y[l, p] * q[i, j, k, p, YVEL] + vEq_vTerm_ym1[l, p] * q[i, j-1, k, p, YVEL]
              vEq_pTerm_yOp[i, j, k, l] += vEq_pTerm_yp1[l, p] * q[i, j+1, k, p, PRES] + vEq_pTerm_y[l, p] * q[i, j, k, p, PRES] + vEq_pTerm_ym1[l, p] * q[i, j-1, k, p, PRES]

              # P equation
              pEq_uTerm_yOp[i, j, k, l] += pEq_uTerm_yp1[l, p] * q[i, j+1, k, p, XVEL] + pEq_uTerm_y[l, p] * q[i, j, k, p, XVEL] + pEq_uTerm_ym1[l, p] * q[i, j-1, k, p, XVEL]
              pEq_vTerm_yOp[i, j, k, l] += pEq_vTerm_yp1[l, p] * q[i, j+1, k, p, YVEL] + pEq_vTerm_y[l, p] * q[i, j, k, p, YVEL] + pEq_vTerm_ym1[l, p] * q[i, j-1, k, p, YVEL]
              pEq_pTerm1_yOp[i, j, k, l] += pEq_pTerm1_yp1[l, p] * q[i, j+1, k, p, PRES] + pEq_pTerm1_y[l, p] * q[i, j, k, p, PRES] + pEq_pTerm1_ym1[l, p] * q[i, j-1, k, p, PRES]
              pEq_pTerm2_yOp[i, j, k, l] += pEq_pTerm2_yp1[l, p] * q[i, j+1, k, p, PRES] + pEq_pTerm2_y[l, p] * q[i, j, k, p, PRES] + pEq_pTerm2_ym1[l, p] * q[i, j-1, k, p, PRES]





    # COMPUTATIONS OF THE Y OPERATORS ON THE STENCIL iMin-1:iMax+1 x jMin:jMax
    for i in range(iMin, iMax+1):
      for j in range(jMin, jMax+1):
        for k in range(spacePolynOrder): # compute qtties for all dofs
          for l in range(spacePolynOrder): # compute qtties for all dofs
            # # U equation
            # uEq_uTerm_ijkl = np.dot(uEq_uTerm_xp1[k], uEq_uTerm_yOp[i+1, j, :, l]) + np.dot(uEq_uTerm_x[k], uEq_uTerm_yOp[i, j, :, l]) \
            #                  + np.dot(uEq_uTerm_xm1[k], uEq_uTerm_yOp[i-1, j, :, l])
            # uEq_vTerm_ijkl = np.dot(uEq_vTerm_xp1[k], uEq_vTerm_yOp[i+1, j, :, l]) + np.dot(uEq_vTerm_x[k], uEq_vTerm_yOp[i, j, :, l]) \
            #                  + np.dot(uEq_vTerm_xm1[k], uEq_vTerm_yOp[i-1, j, :, l])
            # uEq_pTerm_ijkl = np.dot(uEq_pTerm_xp1[k], uEq_pTerm_yOp[i+1, j, :, l]) + np.dot(uEq_pTerm_x[k], uEq_pTerm_yOp[i, j, :, l]) \
            #                  + np.dot(uEq_pTerm_xm1[k], uEq_pTerm_yOp[i-1, j, :, l])


            # # V equation
            # vEq_uTerm_ijkl = np.dot(vEq_uTerm_xp1[k], vEq_uTerm_yOp[i+1, j, :, l]) + np.dot(vEq_uTerm_x[k], vEq_uTerm_yOp[i, j, :, l]) \
            #                   + np.dot(vEq_uTerm_xm1[k], vEq_uTerm_yOp[i-1, j, :, l])
            # vEq_vTerm_ijkl = np.dot(vEq_vTerm_xp1[k], vEq_vTerm_yOp[i+1, j, :, l]) + np.dot(vEq_vTerm_x[k], vEq_vTerm_yOp[i, j, :, l]) \
            #                   + np.dot(vEq_vTerm_xm1[k], vEq_vTerm_yOp[i-1, j, :, l])
            # vEq_pTerm_ijkl = np.dot(vEq_pTerm_xp1[k], vEq_pTerm_yOp[i+1, j, :, l]) + np.dot(vEq_pTerm_x[k], vEq_pTerm_yOp[i, j, :, l]) \
            #                   + np.dot(vEq_pTerm_xm1[k], vEq_pTerm_yOp[i-1, j, :, l])


            # # P equation
            # pEq_uTerm_ijkl = np.dot(pEq_uTerm_xp1[k], pEq_uTerm_yOp[i+1, j, :, l]) + np.dot(pEq_uTerm_x[k], pEq_uTerm_yOp[i, j, :, l]) \
            #                   + np.dot(pEq_uTerm_xm1[k], pEq_uTerm_yOp[i-1, j, :, l])
            # pEq_vTerm_ijkl = np.dot(pEq_vTerm_xp1[k], pEq_vTerm_yOp[i+1, j, :, l]) + np.dot(pEq_vTerm_x[k], pEq_vTerm_yOp[i, j, :, l]) \
            #                   + np.dot(pEq_vTerm_xm1[k], pEq_vTerm_yOp[i-1, j, :, l])
            # pEq_pTerm1_ijkl = np.dot(pEq_pTerm1_xp1[k], pEq_pTerm1_yOp[i+1, j, :, l]) + np.dot(pEq_pTerm1_x[k], pEq_pTerm1_yOp[i, j, :, l]) \
            #                   + np.dot(pEq_pTerm1_xm1[k], pEq_pTerm1_yOp[i-1, j, :, l])
            # pEq_pTerm2_ijkl = np.dot(pEq_pTerm2_xp1[k], pEq_pTerm2_yOp[i+1, j, :, l]) + np.dot(pEq_pTerm2_x[k], pEq_pTerm2_yOp[i, j, :, l]) \
            #                   + np.dot(pEq_pTerm2_xm1[k], pEq_pTerm2_yOp[i-1, j, :, l])

            # U equation
            uEq_uTerm_ijkl = uEq_uTerm_xp1[k, 0] * uEq_uTerm_yOp[i+1, j, 0, l] + uEq_uTerm_x[k, 0] * uEq_uTerm_yOp[i, j, 0, l] + uEq_uTerm_xm1[k, 0] * uEq_uTerm_yOp[i-1, j, 0, l]
            uEq_vTerm_ijkl = uEq_vTerm_xp1[k, 0] * uEq_vTerm_yOp[i+1, j, 0, l] + uEq_vTerm_x[k, 0] * uEq_vTerm_yOp[i, j, 0, l] + uEq_vTerm_xm1[k, 0] * uEq_vTerm_yOp[i-1, j, 0, l]
            uEq_pTerm_ijkl = uEq_pTerm_xp1[k, 0] * uEq_pTerm_yOp[i+1, j, 0, l] + uEq_pTerm_x[k, 0] * uEq_pTerm_yOp[i, j, 0, l] + uEq_pTerm_xm1[k, 0] * uEq_pTerm_yOp[i-1, j, 0, l]


            # V equation
            vEq_uTerm_ijkl = vEq_uTerm_xp1[k, 0] * vEq_uTerm_yOp[i+1, j, 0, l] + vEq_uTerm_x[k, 0] * vEq_uTerm_yOp[i, j, 0, l] + vEq_uTerm_xm1[k, 0] * vEq_uTerm_yOp[i-1, j, 0, l]
            vEq_vTerm_ijkl = vEq_vTerm_xp1[k, 0] * vEq_vTerm_yOp[i+1, j, 0, l] + vEq_vTerm_x[k, 0] * vEq_vTerm_yOp[i, j, 0, l] + vEq_vTerm_xm1[k, 0] * vEq_vTerm_yOp[i-1, j, 0, l]
            vEq_pTerm_ijkl = vEq_pTerm_xp1[k, 0] * vEq_pTerm_yOp[i+1, j, 0, l] + vEq_pTerm_x[k, 0] * vEq_pTerm_yOp[i, j, 0, l] + vEq_pTerm_xm1[k, 0] * vEq_pTerm_yOp[i-1, j, 0, l]


            # P equation
            pEq_uTerm_ijkl = pEq_uTerm_xp1[k, 0] * pEq_uTerm_yOp[i+1, j, 0, l] + pEq_uTerm_x[k, 0] * pEq_uTerm_yOp[i, j, 0, l] + pEq_uTerm_xm1[k, 0] * pEq_uTerm_yOp[i-1, j, 0, l]
            pEq_vTerm_ijkl = pEq_vTerm_xp1[k, 0] * pEq_vTerm_yOp[i+1, j, 0, l] + pEq_vTerm_x[k, 0] * pEq_vTerm_yOp[i, j, 0, l] + pEq_vTerm_xm1[k, 0] * pEq_vTerm_yOp[i-1, j, 0, l]
            pEq_pTerm1_ijkl = pEq_pTerm1_xp1[k, 0] * pEq_pTerm1_yOp[i+1, j, 0, l] + pEq_pTerm1_x[k, 0] * pEq_pTerm1_yOp[i, j, 0, l] + pEq_pTerm1_xm1[k, 0] * pEq_pTerm1_yOp[i-1, j, 0, l]
            pEq_pTerm2_ijkl = pEq_pTerm2_xp1[k, 0] * pEq_pTerm2_yOp[i+1, j, 0, l] + pEq_pTerm2_x[k, 0] * pEq_pTerm2_yOp[i, j, 0, l] + pEq_pTerm2_xm1[k, 0] * pEq_pTerm2_yOp[i-1, j, 0, l]
  
            for p in range(1, spacePolynOrder): 
              # U equation
              uEq_uTerm_ijkl += uEq_uTerm_xp1[k, p] * uEq_uTerm_yOp[i+1, j, p, l] + uEq_uTerm_x[k, p] * uEq_uTerm_yOp[i, j, p, l] + uEq_uTerm_xm1[k, p] * uEq_uTerm_yOp[i-1, j, p, l]
              uEq_vTerm_ijkl += uEq_vTerm_xp1[k, p] * uEq_vTerm_yOp[i+1, j, p, l] + uEq_vTerm_x[k, p] * uEq_vTerm_yOp[i, j, p, l] + uEq_vTerm_xm1[k, p] * uEq_vTerm_yOp[i-1, j, p, l]
              uEq_pTerm_ijkl += uEq_pTerm_xp1[k, p] * uEq_pTerm_yOp[i+1, j, p, l] + uEq_pTerm_x[k, p] * uEq_pTerm_yOp[i, j, p, l] + uEq_pTerm_xm1[k, p] * uEq_pTerm_yOp[i-1, j, p, l]
  
  
              # V equation
              vEq_uTerm_ijkl += vEq_uTerm_xp1[k, p] * vEq_uTerm_yOp[i+1, j, p, l] + vEq_uTerm_x[k, p] * vEq_uTerm_yOp[i, j, p, l] + vEq_uTerm_xm1[k, p] * vEq_uTerm_yOp[i-1, j, p, l]
              vEq_vTerm_ijkl += vEq_vTerm_xp1[k, p] * vEq_vTerm_yOp[i+1, j, p, l] + vEq_vTerm_x[k, p] * vEq_vTerm_yOp[i, j, p, l] + vEq_vTerm_xm1[k, p] * vEq_vTerm_yOp[i-1, j, p, l]
              vEq_pTerm_ijkl += vEq_pTerm_xp1[k, p] * vEq_pTerm_yOp[i+1, j, p, l] + vEq_pTerm_x[k, p] * vEq_pTerm_yOp[i, j, p, l] + vEq_pTerm_xm1[k, p] * vEq_pTerm_yOp[i-1, j, p, l]
  
  
              # P equation
              pEq_uTerm_ijkl += pEq_uTerm_xp1[k, p] * pEq_uTerm_yOp[i+1, j, p, l] + pEq_uTerm_x[k, p] * pEq_uTerm_yOp[i, j, p, l] + pEq_uTerm_xm1[k, p] * pEq_uTerm_yOp[i-1, j, p, l]
              pEq_vTerm_ijkl += pEq_vTerm_xp1[k, p] * pEq_vTerm_yOp[i+1, j, p, l] + pEq_vTerm_x[k, p] * pEq_vTerm_yOp[i, j, p, l] + pEq_vTerm_xm1[k, p] * pEq_vTerm_yOp[i-1, j, p, l]
              pEq_pTerm1_ijkl += pEq_pTerm1_xp1[k, p] * pEq_pTerm1_yOp[i+1, j, p, l] + pEq_pTerm1_x[k, p] * pEq_pTerm1_yOp[i, j, p, l] + pEq_pTerm1_xm1[k, p] * pEq_pTerm1_yOp[i-1, j, p, l]
              pEq_pTerm2_ijkl += pEq_pTerm2_xp1[k, p] * pEq_pTerm2_yOp[i+1, j, p, l] + pEq_pTerm2_x[k, p] * pEq_pTerm2_yOp[i, j, p, l] + pEq_pTerm2_xm1[k, p] * pEq_pTerm2_yOp[i-1, j, p, l]


            ### ASSEMBLING
            divF[i, j, k, l, XVEL] = uEq_uTerm_ijkl + uEq_vTerm_ijkl + uEq_pTerm_ijkl
            divF[i, j, k, l, YVEL] = vEq_uTerm_ijkl + vEq_vTerm_ijkl + vEq_pTerm_ijkl
            divF[i, j, k, l, PRES] = pEq_uTerm_ijkl + pEq_vTerm_ijkl + pEq_pTerm1_ijkl + pEq_pTerm2_ijkl

    return divF





@njit
def get_evaluation_of_arbitrar_order_SUPG_weighted_evolution_operator_AND_physical_terms(q, iMin, iMax, jMin, jMax, spacePolynOrder, evolCoeffs):
    # allocation de variables pour chaque coeff
    # u equation - u term
    uEq_uTerm_xp1, uEq_uTerm_x, uEq_uTerm_xm1 = evolCoeffs[0]
    uEq_uTerm_yp1, uEq_uTerm_y, uEq_uTerm_ym1 = evolCoeffs[1]

    # u equation - v term
    uEq_vTerm_xp1, uEq_vTerm_x, uEq_vTerm_xm1 = evolCoeffs[2]
    uEq_vTerm_yp1, uEq_vTerm_y, uEq_vTerm_ym1 = evolCoeffs[3]

    # u equation - p term
    uEq_pTerm_xp1, uEq_pTerm_x, uEq_pTerm_xm1 = evolCoeffs[4]
    uEq_pTerm_yp1, uEq_pTerm_y, uEq_pTerm_ym1 = evolCoeffs[5]

    # v equation - u term
    vEq_uTerm_xp1, vEq_uTerm_x, vEq_uTerm_xm1 = evolCoeffs[6]
    vEq_uTerm_yp1, vEq_uTerm_y, vEq_uTerm_ym1 = evolCoeffs[7]

    # v equation - v term
    vEq_vTerm_xp1, vEq_vTerm_x, vEq_vTerm_xm1 = evolCoeffs[8]
    vEq_vTerm_yp1, vEq_vTerm_y, vEq_vTerm_ym1 = evolCoeffs[9]

    # v equation - p term
    vEq_pTerm_xp1, vEq_pTerm_x, vEq_pTerm_xm1 = evolCoeffs[10]
    vEq_pTerm_yp1, vEq_pTerm_y, vEq_pTerm_ym1 = evolCoeffs[11]

    # p equation - u term
    pEq_uTerm_xp1, pEq_uTerm_x, pEq_uTerm_xm1 = evolCoeffs[12]
    pEq_uTerm_yp1, pEq_uTerm_y, pEq_uTerm_ym1 = evolCoeffs[13]

    # p equation - v term
    pEq_vTerm_xp1, pEq_vTerm_x, pEq_vTerm_xm1 = evolCoeffs[14]
    pEq_vTerm_yp1, pEq_vTerm_y, pEq_vTerm_ym1 = evolCoeffs[15]

    # p equation - p term (cas spécial avec mass et second_der)
    pEq_pTerm1_xp1, pEq_pTerm1_x, pEq_pTerm1_xm1 = evolCoeffs[16]
    pEq_pTerm1_yp1, pEq_pTerm1_y, pEq_pTerm1_ym1 = evolCoeffs[17]

    pEq_pTerm2_xp1, pEq_pTerm2_x, pEq_pTerm2_xm1 = evolCoeffs[18]
    pEq_pTerm2_yp1, pEq_pTerm2_y, pEq_pTerm2_ym1 = evolCoeffs[19]

    divF = np.zeros((np.shape(q)))
    physicalTerms = np.zeros((np.shape(q))) # dx_p, dy_p and div U in this order
    # INTERMEDIATE QUANTITIES
    shape = np.shape(q)[:-1]
    uEq_uTerm_yOp, uEq_vTerm_yOp, uEq_pTerm_yOp, vEq_uTerm_yOp, vEq_vTerm_yOp, vEq_pTerm_yOp, \
      pEq_uTerm_yOp, pEq_vTerm_yOp, pEq_pTerm1_yOp, pEq_pTerm2_yOp = np.zeros(((10, ) + shape))


    # COMPUTATIONS OF THE Y OPERATORS ON THE STENCIL iMin-1:iMax+1 x jMin:jMax
    for i in range(iMin-1, iMax+2):
      for j in range(jMin, jMax+1):
        for k in range(spacePolynOrder): # compute qtties for all dofs
          for l in range(spacePolynOrder): # compute qtties for all dofs
            # U equation
            uEq_uTerm_yOp[i, j, k, l] = uEq_uTerm_yp1[l, 0] * q[i, j+1, k, 0, XVEL] + uEq_uTerm_y[l, 0] * q[i, j, k, 0, XVEL] + uEq_uTerm_ym1[l, 0] * q[i, j-1, k, 0, XVEL]
            uEq_vTerm_yOp[i, j, k, l] = uEq_vTerm_yp1[l, 0] * q[i, j+1, k, 0, YVEL] + uEq_vTerm_y[l, 0] * q[i, j, k, 0, YVEL] + uEq_vTerm_ym1[l, 0] * q[i, j-1, k, 0, YVEL]
            uEq_pTerm_yOp[i, j, k, l] = uEq_pTerm_yp1[l, 0] * q[i, j+1, k, 0, PRES] + uEq_pTerm_y[l, 0] * q[i, j, k, 0, PRES] + uEq_pTerm_ym1[l, 0] * q[i, j-1, k, 0, PRES]


            # V equation
            vEq_uTerm_yOp[i, j, k, l] = vEq_uTerm_yp1[l, 0] * q[i, j+1, k, 0, XVEL] + vEq_uTerm_y[l, 0] * q[i, j, k, 0, XVEL] + vEq_uTerm_ym1[l, 0] * q[i, j-1, k, 0, XVEL]
            vEq_vTerm_yOp[i, j, k, l] = vEq_vTerm_yp1[l, 0] * q[i, j+1, k, 0, YVEL] + vEq_vTerm_y[l, 0] * q[i, j, k, 0, YVEL] + vEq_vTerm_ym1[l, 0] * q[i, j-1, k, 0, YVEL]
            vEq_pTerm_yOp[i, j, k, l] = vEq_pTerm_yp1[l, 0] * q[i, j+1, k, 0, PRES] + vEq_pTerm_y[l, 0] * q[i, j, k, 0, PRES] + vEq_pTerm_ym1[l, 0] * q[i, j-1, k, 0, PRES]


            # P equation
            pEq_uTerm_yOp[i, j, k, l] = pEq_uTerm_yp1[l, 0] * q[i, j+1, k, 0, XVEL] + pEq_uTerm_y[l, 0] * q[i, j, k, 0, XVEL] + pEq_uTerm_ym1[l, 0] * q[i, j-1, k, 0, XVEL]
            pEq_vTerm_yOp[i, j, k, l] = pEq_vTerm_yp1[l, 0] * q[i, j+1, k, 0, YVEL] + pEq_vTerm_y[l, 0] * q[i, j, k, 0, YVEL] + pEq_vTerm_ym1[l, 0] * q[i, j-1, k, 0, YVEL]
            pEq_pTerm1_yOp[i, j, k, l] = pEq_pTerm1_yp1[l, 0] * q[i, j+1, k, 0, PRES] + pEq_pTerm1_y[l, 0] * q[i, j, k, 0, PRES] + pEq_pTerm1_ym1[l, 0] * q[i, j-1, k, 0, PRES]
            pEq_pTerm2_yOp[i, j, k, l] = pEq_pTerm2_yp1[l, 0] * q[i, j+1, k, 0, PRES] + pEq_pTerm2_y[l, 0] * q[i, j, k, 0, PRES] + pEq_pTerm2_ym1[l, 0] * q[i, j-1, k, 0, PRES]

            for p in range(1, spacePolynOrder): 
              # U equation
              uEq_uTerm_yOp[i, j, k, l] += uEq_uTerm_yp1[l, p] * q[i, j+1, k, p, XVEL] + uEq_uTerm_y[l, p] * q[i, j, k, p, XVEL] + uEq_uTerm_ym1[l, p] * q[i, j-1, k, p, XVEL]
              uEq_vTerm_yOp[i, j, k, l] += uEq_vTerm_yp1[l, p] * q[i, j+1, k, p, YVEL] + uEq_vTerm_y[l, p] * q[i, j, k, p, YVEL] + uEq_vTerm_ym1[l, p] * q[i, j-1, k, p, YVEL]
              uEq_pTerm_yOp[i, j, k, l] += uEq_pTerm_yp1[l, p] * q[i, j+1, k, p, PRES] + uEq_pTerm_y[l, p] * q[i, j, k, p, PRES] + uEq_pTerm_ym1[l, p] * q[i, j-1, k, p, PRES]

              # V equation
              vEq_uTerm_yOp[i, j, k, l] += vEq_uTerm_yp1[l, p] * q[i, j+1, k, p, XVEL] + vEq_uTerm_y[l, p] * q[i, j, k, p, XVEL] + vEq_uTerm_ym1[l, p] * q[i, j-1, k, p, XVEL]
              vEq_vTerm_yOp[i, j, k, l] += vEq_vTerm_yp1[l, p] * q[i, j+1, k, p, YVEL] + vEq_vTerm_y[l, p] * q[i, j, k, p, YVEL] + vEq_vTerm_ym1[l, p] * q[i, j-1, k, p, YVEL]
              vEq_pTerm_yOp[i, j, k, l] += vEq_pTerm_yp1[l, p] * q[i, j+1, k, p, PRES] + vEq_pTerm_y[l, p] * q[i, j, k, p, PRES] + vEq_pTerm_ym1[l, p] * q[i, j-1, k, p, PRES]

              # P equation
              pEq_uTerm_yOp[i, j, k, l] += pEq_uTerm_yp1[l, p] * q[i, j+1, k, p, XVEL] + pEq_uTerm_y[l, p] * q[i, j, k, p, XVEL] + pEq_uTerm_ym1[l, p] * q[i, j-1, k, p, XVEL]
              pEq_vTerm_yOp[i, j, k, l] += pEq_vTerm_yp1[l, p] * q[i, j+1, k, p, YVEL] + pEq_vTerm_y[l, p] * q[i, j, k, p, YVEL] + pEq_vTerm_ym1[l, p] * q[i, j-1, k, p, YVEL]
              pEq_pTerm1_yOp[i, j, k, l] += pEq_pTerm1_yp1[l, p] * q[i, j+1, k, p, PRES] + pEq_pTerm1_y[l, p] * q[i, j, k, p, PRES] + pEq_pTerm1_ym1[l, p] * q[i, j-1, k, p, PRES]
              pEq_pTerm2_yOp[i, j, k, l] += pEq_pTerm2_yp1[l, p] * q[i, j+1, k, p, PRES] + pEq_pTerm2_y[l, p] * q[i, j, k, p, PRES] + pEq_pTerm2_ym1[l, p] * q[i, j-1, k, p, PRES]





    # COMPUTATIONS OF THE Y OPERATORS ON THE STENCIL iMin-1:iMax+1 x jMin:jMax
    for i in range(iMin, iMax+1):
      for j in range(jMin, jMax+1):
        for k in range(spacePolynOrder): # compute qtties for all dofs
          for l in range(spacePolynOrder): # compute qtties for all dofs
            # U equation
            uEq_uTerm_ijkl = uEq_uTerm_xp1[k, 0] * uEq_uTerm_yOp[i+1, j, 0, l] + uEq_uTerm_x[k, 0] * uEq_uTerm_yOp[i, j, 0, l] + uEq_uTerm_xm1[k, 0] * uEq_uTerm_yOp[i-1, j, 0, l]
            uEq_vTerm_ijkl = uEq_vTerm_xp1[k, 0] * uEq_vTerm_yOp[i+1, j, 0, l] + uEq_vTerm_x[k, 0] * uEq_vTerm_yOp[i, j, 0, l] + uEq_vTerm_xm1[k, 0] * uEq_vTerm_yOp[i-1, j, 0, l]
            uEq_pTerm_ijkl = uEq_pTerm_xp1[k, 0] * uEq_pTerm_yOp[i+1, j, 0, l] + uEq_pTerm_x[k, 0] * uEq_pTerm_yOp[i, j, 0, l] + uEq_pTerm_xm1[k, 0] * uEq_pTerm_yOp[i-1, j, 0, l]


            # V equation
            vEq_uTerm_ijkl = vEq_uTerm_xp1[k, 0] * vEq_uTerm_yOp[i+1, j, 0, l] + vEq_uTerm_x[k, 0] * vEq_uTerm_yOp[i, j, 0, l] + vEq_uTerm_xm1[k, 0] * vEq_uTerm_yOp[i-1, j, 0, l]
            vEq_vTerm_ijkl = vEq_vTerm_xp1[k, 0] * vEq_vTerm_yOp[i+1, j, 0, l] + vEq_vTerm_x[k, 0] * vEq_vTerm_yOp[i, j, 0, l] + vEq_vTerm_xm1[k, 0] * vEq_vTerm_yOp[i-1, j, 0, l]
            vEq_pTerm_ijkl = vEq_pTerm_xp1[k, 0] * vEq_pTerm_yOp[i+1, j, 0, l] + vEq_pTerm_x[k, 0] * vEq_pTerm_yOp[i, j, 0, l] + vEq_pTerm_xm1[k, 0] * vEq_pTerm_yOp[i-1, j, 0, l]


            # P equation
            pEq_uTerm_ijkl = pEq_uTerm_xp1[k, 0] * pEq_uTerm_yOp[i+1, j, 0, l] + pEq_uTerm_x[k, 0] * pEq_uTerm_yOp[i, j, 0, l] + pEq_uTerm_xm1[k, 0] * pEq_uTerm_yOp[i-1, j, 0, l]
            pEq_vTerm_ijkl = pEq_vTerm_xp1[k, 0] * pEq_vTerm_yOp[i+1, j, 0, l] + pEq_vTerm_x[k, 0] * pEq_vTerm_yOp[i, j, 0, l] + pEq_vTerm_xm1[k, 0] * pEq_vTerm_yOp[i-1, j, 0, l]
            pEq_pTerm1_ijkl = pEq_pTerm1_xp1[k, 0] * pEq_pTerm1_yOp[i+1, j, 0, l] + pEq_pTerm1_x[k, 0] * pEq_pTerm1_yOp[i, j, 0, l] + pEq_pTerm1_xm1[k, 0] * pEq_pTerm1_yOp[i-1, j, 0, l]
            pEq_pTerm2_ijkl = pEq_pTerm2_xp1[k, 0] * pEq_pTerm2_yOp[i+1, j, 0, l] + pEq_pTerm2_x[k, 0] * pEq_pTerm2_yOp[i, j, 0, l] + pEq_pTerm2_xm1[k, 0] * pEq_pTerm2_yOp[i-1, j, 0, l]
  
            for p in range(1, spacePolynOrder): 
              # U equation
              uEq_uTerm_ijkl += uEq_uTerm_xp1[k, p] * uEq_uTerm_yOp[i+1, j, p, l] + uEq_uTerm_x[k, p] * uEq_uTerm_yOp[i, j, p, l] + uEq_uTerm_xm1[k, p] * uEq_uTerm_yOp[i-1, j, p, l]
              uEq_vTerm_ijkl += uEq_vTerm_xp1[k, p] * uEq_vTerm_yOp[i+1, j, p, l] + uEq_vTerm_x[k, p] * uEq_vTerm_yOp[i, j, p, l] + uEq_vTerm_xm1[k, p] * uEq_vTerm_yOp[i-1, j, p, l]
              uEq_pTerm_ijkl += uEq_pTerm_xp1[k, p] * uEq_pTerm_yOp[i+1, j, p, l] + uEq_pTerm_x[k, p] * uEq_pTerm_yOp[i, j, p, l] + uEq_pTerm_xm1[k, p] * uEq_pTerm_yOp[i-1, j, p, l]
  
  
              # V equation
              vEq_uTerm_ijkl += vEq_uTerm_xp1[k, p] * vEq_uTerm_yOp[i+1, j, p, l] + vEq_uTerm_x[k, p] * vEq_uTerm_yOp[i, j, p, l] + vEq_uTerm_xm1[k, p] * vEq_uTerm_yOp[i-1, j, p, l]
              vEq_vTerm_ijkl += vEq_vTerm_xp1[k, p] * vEq_vTerm_yOp[i+1, j, p, l] + vEq_vTerm_x[k, p] * vEq_vTerm_yOp[i, j, p, l] + vEq_vTerm_xm1[k, p] * vEq_vTerm_yOp[i-1, j, p, l]
              vEq_pTerm_ijkl += vEq_pTerm_xp1[k, p] * vEq_pTerm_yOp[i+1, j, p, l] + vEq_pTerm_x[k, p] * vEq_pTerm_yOp[i, j, p, l] + vEq_pTerm_xm1[k, p] * vEq_pTerm_yOp[i-1, j, p, l]
  
  
              # P equation
              pEq_uTerm_ijkl += pEq_uTerm_xp1[k, p] * pEq_uTerm_yOp[i+1, j, p, l] + pEq_uTerm_x[k, p] * pEq_uTerm_yOp[i, j, p, l] + pEq_uTerm_xm1[k, p] * pEq_uTerm_yOp[i-1, j, p, l]
              pEq_vTerm_ijkl += pEq_vTerm_xp1[k, p] * pEq_vTerm_yOp[i+1, j, p, l] + pEq_vTerm_x[k, p] * pEq_vTerm_yOp[i, j, p, l] + pEq_vTerm_xm1[k, p] * pEq_vTerm_yOp[i-1, j, p, l]
              pEq_pTerm1_ijkl += pEq_pTerm1_xp1[k, p] * pEq_pTerm1_yOp[i+1, j, p, l] + pEq_pTerm1_x[k, p] * pEq_pTerm1_yOp[i, j, p, l] + pEq_pTerm1_xm1[k, p] * pEq_pTerm1_yOp[i-1, j, p, l]
              pEq_pTerm2_ijkl += pEq_pTerm2_xp1[k, p] * pEq_pTerm2_yOp[i+1, j, p, l] + pEq_pTerm2_x[k, p] * pEq_pTerm2_yOp[i, j, p, l] + pEq_pTerm2_xm1[k, p] * pEq_pTerm2_yOp[i-1, j, p, l]


            ### ASSEMBLINGS
            divF[i, j, k, l, XVEL] = uEq_uTerm_ijkl + uEq_vTerm_ijkl + uEq_pTerm_ijkl
            divF[i, j, k, l, YVEL] = vEq_uTerm_ijkl + vEq_vTerm_ijkl + vEq_pTerm_ijkl
            divF[i, j, k, l, PRES] = pEq_uTerm_ijkl + pEq_vTerm_ijkl + pEq_pTerm1_ijkl + pEq_pTerm2_ijkl

            physicalTerms[i, j, k, l, XVEL] = uEq_pTerm_ijkl
            physicalTerms[i, j, k, l, YVEL] = vEq_pTerm_ijkl
            physicalTerms[i, j, k, l, PRES] = pEq_uTerm_ijkl + pEq_vTerm_ijkl
            

    return divF, physicalTerms





@njit
def get_evaluation_of_arbitrar_order_SUPG_physical_terms(q, iMin, iMax, jMin, jMax, spacePolynOrder, evolCoeffs):
    # allocation de variables pour chaque coeff
    # u equation - p term
    uEq_pTerm_xp1, uEq_pTerm_x, uEq_pTerm_xm1 = evolCoeffs[4]
    uEq_pTerm_yp1, uEq_pTerm_y, uEq_pTerm_ym1 = evolCoeffs[5]

    # v equation - p term
    vEq_pTerm_xp1, vEq_pTerm_x, vEq_pTerm_xm1 = evolCoeffs[10]
    vEq_pTerm_yp1, vEq_pTerm_y, vEq_pTerm_ym1 = evolCoeffs[11]

    # p equation - u term
    pEq_uTerm_xp1, pEq_uTerm_x, pEq_uTerm_xm1 = evolCoeffs[12]
    pEq_uTerm_yp1, pEq_uTerm_y, pEq_uTerm_ym1 = evolCoeffs[13]

    # p equation - v term
    pEq_vTerm_xp1, pEq_vTerm_x, pEq_vTerm_xm1 = evolCoeffs[14]
    pEq_vTerm_yp1, pEq_vTerm_y, pEq_vTerm_ym1 = evolCoeffs[15]

    physicalTerms = np.zeros((np.shape(q))) # dx_p, dy_p and div U in this order
    # INTERMEDIATE QUANTITIES
    shape = np.shape(q)[:-1]
    uEq_pTerm_yOp, vEq_pTerm_yOp, pEq_uTerm_yOp, pEq_vTerm_yOp = np.zeros(((4, ) + shape))


    # COMPUTATIONS OF THE Y OPERATORS ON THE STENCIL iMin-1:iMax+1 x jMin:jMax
    for i in range(iMin-1, iMax+2):
      for j in range(jMin, jMax+1):
        for k in range(spacePolynOrder): # compute qtties for all dofs
          for l in range(spacePolynOrder): # compute qtties for all dofs
            # U equation
            uEq_pTerm_yOp[i, j, k, l] = uEq_pTerm_yp1[l, 0] * q[i, j+1, k, 0, PRES] + uEq_pTerm_y[l, 0] * q[i, j, k, 0, PRES] + uEq_pTerm_ym1[l, 0] * q[i, j-1, k, 0, PRES]

            # V equation
            vEq_pTerm_yOp[i, j, k, l] = vEq_pTerm_yp1[l, 0] * q[i, j+1, k, 0, PRES] + vEq_pTerm_y[l, 0] * q[i, j, k, 0, PRES] + vEq_pTerm_ym1[l, 0] * q[i, j-1, k, 0, PRES]

            # P equation
            pEq_uTerm_yOp[i, j, k, l] = pEq_uTerm_yp1[l, 0] * q[i, j+1, k, 0, XVEL] + pEq_uTerm_y[l, 0] * q[i, j, k, 0, XVEL] + pEq_uTerm_ym1[l, 0] * q[i, j-1, k, 0, XVEL]
            pEq_vTerm_yOp[i, j, k, l] = pEq_vTerm_yp1[l, 0] * q[i, j+1, k, 0, YVEL] + pEq_vTerm_y[l, 0] * q[i, j, k, 0, YVEL] + pEq_vTerm_ym1[l, 0] * q[i, j-1, k, 0, YVEL]
            
            for p in range(1, spacePolynOrder): 
              # U equation
              uEq_pTerm_yOp[i, j, k, l] += uEq_pTerm_yp1[l, p] * q[i, j+1, k, p, PRES] + uEq_pTerm_y[l, p] * q[i, j, k, p, PRES] + uEq_pTerm_ym1[l, p] * q[i, j-1, k, p, PRES]

              # V equation
              vEq_pTerm_yOp[i, j, k, l] += vEq_pTerm_yp1[l, p] * q[i, j+1, k, p, PRES] + vEq_pTerm_y[l, p] * q[i, j, k, p, PRES] + vEq_pTerm_ym1[l, p] * q[i, j-1, k, p, PRES]

              # P equation
              pEq_uTerm_yOp[i, j, k, l] += pEq_uTerm_yp1[l, p] * q[i, j+1, k, p, XVEL] + pEq_uTerm_y[l, p] * q[i, j, k, p, XVEL] + pEq_uTerm_ym1[l, p] * q[i, j-1, k, p, XVEL]
              pEq_vTerm_yOp[i, j, k, l] += pEq_vTerm_yp1[l, p] * q[i, j+1, k, p, YVEL] + pEq_vTerm_y[l, p] * q[i, j, k, p, YVEL] + pEq_vTerm_ym1[l, p] * q[i, j-1, k, p, YVEL]



    # COMPUTATIONS OF THE Y OPERATORS ON THE STENCIL iMin-1:iMax+1 x jMin:jMax
    for i in range(iMin, iMax+1):
      for j in range(jMin, jMax+1):
        for k in range(spacePolynOrder): # compute qtties for all dofs
          for l in range(spacePolynOrder): # compute qtties for all dofs
            # U equation
            uEq_pTerm_ijkl = uEq_pTerm_xp1[k, 0] * uEq_pTerm_yOp[i+1, j, 0, l] + uEq_pTerm_x[k, 0] * uEq_pTerm_yOp[i, j, 0, l] + uEq_pTerm_xm1[k, 0] * uEq_pTerm_yOp[i-1, j, 0, l]

            # V equation
            vEq_pTerm_ijkl = vEq_pTerm_xp1[k, 0] * vEq_pTerm_yOp[i+1, j, 0, l] + vEq_pTerm_x[k, 0] * vEq_pTerm_yOp[i, j, 0, l] + vEq_pTerm_xm1[k, 0] * vEq_pTerm_yOp[i-1, j, 0, l]

            # P equation
            pEq_uTerm_ijkl = pEq_uTerm_xp1[k, 0] * pEq_uTerm_yOp[i+1, j, 0, l] + pEq_uTerm_x[k, 0] * pEq_uTerm_yOp[i, j, 0, l] + pEq_uTerm_xm1[k, 0] * pEq_uTerm_yOp[i-1, j, 0, l]
            pEq_vTerm_ijkl = pEq_vTerm_xp1[k, 0] * pEq_vTerm_yOp[i+1, j, 0, l] + pEq_vTerm_x[k, 0] * pEq_vTerm_yOp[i, j, 0, l] + pEq_vTerm_xm1[k, 0] * pEq_vTerm_yOp[i-1, j, 0, l]
            
            for p in range(1, spacePolynOrder): 
              # U equation
              uEq_pTerm_ijkl += uEq_pTerm_xp1[k, p] * uEq_pTerm_yOp[i+1, j, p, l] + uEq_pTerm_x[k, p] * uEq_pTerm_yOp[i, j, p, l] + uEq_pTerm_xm1[k, p] * uEq_pTerm_yOp[i-1, j, p, l]
  
              # V equation
              vEq_pTerm_ijkl += vEq_pTerm_xp1[k, p] * vEq_pTerm_yOp[i+1, j, p, l] + vEq_pTerm_x[k, p] * vEq_pTerm_yOp[i, j, p, l] + vEq_pTerm_xm1[k, p] * vEq_pTerm_yOp[i-1, j, p, l]
  
              # P equation
              pEq_uTerm_ijkl += pEq_uTerm_xp1[k, p] * pEq_uTerm_yOp[i+1, j, p, l] + pEq_uTerm_x[k, p] * pEq_uTerm_yOp[i, j, p, l] + pEq_uTerm_xm1[k, p] * pEq_uTerm_yOp[i-1, j, p, l]
              pEq_vTerm_ijkl += pEq_vTerm_xp1[k, p] * pEq_vTerm_yOp[i+1, j, p, l] + pEq_vTerm_x[k, p] * pEq_vTerm_yOp[i, j, p, l] + pEq_vTerm_xm1[k, p] * pEq_vTerm_yOp[i-1, j, p, l]
              

            ### ASSEMBLINGS
            physicalTerms[i, j, k, l, XVEL] = uEq_pTerm_ijkl
            physicalTerms[i, j, k, l, YVEL] = vEq_pTerm_ijkl
            physicalTerms[i, j, k, l, PRES] = pEq_uTerm_ijkl + pEq_vTerm_ijkl

    return physicalTerms





@njit
def get_evaluation_of_arbitrar_order_SUPG_weighted_mass_operator(q, iMin, iMax, jMin, jMax, spacePolynOrder, massCoeffs):
    # allocation de variables pour chaque coeff
    # u equation - u term
    uEq_uTerm_xp1, uEq_uTerm_x, uEq_uTerm_xm1 = massCoeffs[0]
    uEq_uTerm_yp1, uEq_uTerm_y, uEq_uTerm_ym1 = massCoeffs[1]

    # u equation - v term
    uEq_vTerm_xp1, uEq_vTerm_x, uEq_vTerm_xm1 = massCoeffs[2]
    uEq_vTerm_yp1, uEq_vTerm_y, uEq_vTerm_ym1 = massCoeffs[3]

    # u equation - p term
    uEq_pTerm_xp1, uEq_pTerm_x, uEq_pTerm_xm1 = massCoeffs[4]
    uEq_pTerm_yp1, uEq_pTerm_y, uEq_pTerm_ym1 = massCoeffs[5]

    # v equation - u term
    vEq_uTerm_xp1, vEq_uTerm_x, vEq_uTerm_xm1 = massCoeffs[6]
    vEq_uTerm_yp1, vEq_uTerm_y, vEq_uTerm_ym1 = massCoeffs[7]

    # v equation - v term
    vEq_vTerm_xp1, vEq_vTerm_x, vEq_vTerm_xm1 = massCoeffs[8]
    vEq_vTerm_yp1, vEq_vTerm_y, vEq_vTerm_ym1 = massCoeffs[9]

    # v equation - p term
    vEq_pTerm_xp1, vEq_pTerm_x, vEq_pTerm_xm1 = massCoeffs[10]
    vEq_pTerm_yp1, vEq_pTerm_y, vEq_pTerm_ym1 = massCoeffs[11]

    # p equation - u term
    pEq_uTerm_xp1, pEq_uTerm_x, pEq_uTerm_xm1 = massCoeffs[12]
    pEq_uTerm_yp1, pEq_uTerm_y, pEq_uTerm_ym1 = massCoeffs[13]

    # p equation - v term
    pEq_vTerm_xp1, pEq_vTerm_x, pEq_vTerm_xm1 = massCoeffs[14]
    pEq_vTerm_yp1, pEq_vTerm_y, pEq_vTerm_ym1 = massCoeffs[15]

    # p equation - p term (cas spécial avec mass et second_der)
    pEq_pTerm_xp1, pEq_pTerm_x, pEq_pTerm_xm1 = massCoeffs[16]
    pEq_pTerm_yp1, pEq_pTerm_y, pEq_pTerm_ym1 = massCoeffs[17]


    # print("="*30, "\n"*2)
    # print(" "*14, "Test", "\n"*2)
    # print("="*30, "\n"*2)


    
    mass_q = np.zeros((np.shape(q)))
    # INTERMEDIATE QUANTITIES
    shape = np.shape(q)[:-1]
    uEq_uTerm_yOp, uEq_vTerm_yOp, uEq_pTerm_yOp, vEq_uTerm_yOp, vEq_vTerm_yOp, vEq_pTerm_yOp, \
      pEq_uTerm_yOp, pEq_vTerm_yOp, pEq_pTerm_yOp, pEq_pTerm2_yOp = np.zeros(((10, ) + shape))


    # COMPUTATIONS OF THE Y OPERATORS ON THE STENCIL iMin-1:iMax+1 x jMin:jMax
    for i in range(iMin-1, iMax+2):
      for j in range(jMin, jMax+1):
        for k in range(spacePolynOrder): # compute qtties for all dofs
          for l in range(spacePolynOrder): # compute qtties for all dofs
            # U equation
            uEq_uTerm_yOp[i, j, k, l] = uEq_uTerm_yp1[l, 0] * q[i, j+1, k, 0, XVEL] + uEq_uTerm_y[l, 0] * q[i, j, k, 0, XVEL] + uEq_uTerm_ym1[l, 0] * q[i, j-1, k, 0, XVEL]
            # uEq_vTerm_yOp[i, j, k, l] = uEq_vTerm_yp1[l, 0] * q[i, j+1, k, 0, YVEL] + uEq_vTerm_y[l, 0] * q[i, j, k, 0, YVEL] + uEq_vTerm_ym1[l, 0] * q[i, j-1, k, 0, YVEL]
            uEq_pTerm_yOp[i, j, k, l] = uEq_pTerm_yp1[l, 0] * q[i, j+1, k, 0, PRES] + uEq_pTerm_y[l, 0] * q[i, j, k, 0, PRES] + uEq_pTerm_ym1[l, 0] * q[i, j-1, k, 0, PRES]


            # V equation
            # vEq_uTerm_yOp[i, j, k, l] = vEq_uTerm_yp1[l, 0] * q[i, j+1, k, 0, XVEL] + vEq_uTerm_y[l, 0] * q[i, j, k, 0, XVEL] + vEq_uTerm_ym1[l, 0] * q[i, j-1, k, 0, XVEL]
            vEq_vTerm_yOp[i, j, k, l] = vEq_vTerm_yp1[l, 0] * q[i, j+1, k, 0, YVEL] + vEq_vTerm_y[l, 0] * q[i, j, k, 0, YVEL] + vEq_vTerm_ym1[l, 0] * q[i, j-1, k, 0, YVEL]
            vEq_pTerm_yOp[i, j, k, l] = vEq_pTerm_yp1[l, 0] * q[i, j+1, k, 0, PRES] + vEq_pTerm_y[l, 0] * q[i, j, k, 0, PRES] + vEq_pTerm_ym1[l, 0] * q[i, j-1, k, 0, PRES]


            # P equation
            pEq_uTerm_yOp[i, j, k, l] = pEq_uTerm_yp1[l, 0] * q[i, j+1, k, 0, XVEL] + pEq_uTerm_y[l, 0] * q[i, j, k, 0, XVEL] + pEq_uTerm_ym1[l, 0] * q[i, j-1, k, 0, XVEL]
            pEq_vTerm_yOp[i, j, k, l] = pEq_vTerm_yp1[l, 0] * q[i, j+1, k, 0, YVEL] + pEq_vTerm_y[l, 0] * q[i, j, k, 0, YVEL] + pEq_vTerm_ym1[l, 0] * q[i, j-1, k, 0, YVEL]
            pEq_pTerm_yOp[i, j, k, l] = pEq_pTerm_yp1[l, 0] * q[i, j+1, k, 0, PRES] + pEq_pTerm_y[l, 0] * q[i, j, k, 0, PRES] + pEq_pTerm_ym1[l, 0] * q[i, j-1, k, 0, PRES]

            for p in range(1, spacePolynOrder): 
              # U equation
              uEq_uTerm_yOp[i, j, k, l] += uEq_uTerm_yp1[l, p] * q[i, j+1, k, p, XVEL] + uEq_uTerm_y[l, p] * q[i, j, k, p, XVEL] + uEq_uTerm_ym1[l, p] * q[i, j-1, k, p, XVEL]
              # uEq_vTerm_yOp[i, j, k, l] += uEq_vTerm_yp1[l, p] * q[i, j+1, k, p, YVEL] + uEq_vTerm_y[l, p] * q[i, j, k, p, YVEL] + uEq_vTerm_ym1[l, p] * q[i, j-1, k, p, YVEL]
              uEq_pTerm_yOp[i, j, k, l] += uEq_pTerm_yp1[l, p] * q[i, j+1, k, p, PRES] + uEq_pTerm_y[l, p] * q[i, j, k, p, PRES] + uEq_pTerm_ym1[l, p] * q[i, j-1, k, p, PRES]

              # V equation
              # vEq_uTerm_yOp[i, j, k, l] += vEq_uTerm_yp1[l, p] * q[i, j+1, k, p, XVEL] + vEq_uTerm_y[l, p] * q[i, j, k, p, XVEL] + vEq_uTerm_ym1[l, p] * q[i, j-1, k, p, XVEL]
              vEq_vTerm_yOp[i, j, k, l] += vEq_vTerm_yp1[l, p] * q[i, j+1, k, p, YVEL] + vEq_vTerm_y[l, p] * q[i, j, k, p, YVEL] + vEq_vTerm_ym1[l, p] * q[i, j-1, k, p, YVEL]
              vEq_pTerm_yOp[i, j, k, l] += vEq_pTerm_yp1[l, p] * q[i, j+1, k, p, PRES] + vEq_pTerm_y[l, p] * q[i, j, k, p, PRES] + vEq_pTerm_ym1[l, p] * q[i, j-1, k, p, PRES]

              # P equation
              pEq_uTerm_yOp[i, j, k, l] += pEq_uTerm_yp1[l, p] * q[i, j+1, k, p, XVEL] + pEq_uTerm_y[l, p] * q[i, j, k, p, XVEL] + pEq_uTerm_ym1[l, p] * q[i, j-1, k, p, XVEL]
              pEq_vTerm_yOp[i, j, k, l] += pEq_vTerm_yp1[l, p] * q[i, j+1, k, p, YVEL] + pEq_vTerm_y[l, p] * q[i, j, k, p, YVEL] + pEq_vTerm_ym1[l, p] * q[i, j-1, k, p, YVEL]
              pEq_pTerm_yOp[i, j, k, l] += pEq_pTerm_yp1[l, p] * q[i, j+1, k, p, PRES] + pEq_pTerm_y[l, p] * q[i, j, k, p, PRES] + pEq_pTerm_ym1[l, p] * q[i, j-1, k, p, PRES]





    # COMPUTATIONS OF THE Y OPERATORS ON THE STENCIL iMin-1:iMax+1 x jMin:jMax
    for i in range(iMin, iMax+1):
      for j in range(jMin, jMax+1):
        for k in range(spacePolynOrder): # compute qtties for all dofs
          for l in range(spacePolynOrder): # compute qtties for all dofs
            # U equation
            uEq_uTerm_ijkl = uEq_uTerm_xp1[k, 0] * uEq_uTerm_yOp[i+1, j, 0, l] + uEq_uTerm_x[k, 0] * uEq_uTerm_yOp[i, j, 0, l] + uEq_uTerm_xm1[k, 0] * uEq_uTerm_yOp[i-1, j, 0, l]
            # uEq_vTerm_ijkl = uEq_vTerm_xp1[k, 0] * uEq_vTerm_yOp[i+1, j, 0, l] + uEq_vTerm_x[k, 0] * uEq_vTerm_yOp[i, j, 0, l] + uEq_vTerm_xm1[k, 0] * uEq_vTerm_yOp[i-1, j, 0, l]
            uEq_pTerm_ijkl = uEq_pTerm_xp1[k, 0] * uEq_pTerm_yOp[i+1, j, 0, l] + uEq_pTerm_x[k, 0] * uEq_pTerm_yOp[i, j, 0, l] + uEq_pTerm_xm1[k, 0] * uEq_pTerm_yOp[i-1, j, 0, l]


            # V equation
            # vEq_uTerm_ijkl = vEq_uTerm_xp1[k, 0] * vEq_uTerm_yOp[i+1, j, 0, l] + vEq_uTerm_x[k, 0] * vEq_uTerm_yOp[i, j, 0, l] + vEq_uTerm_xm1[k, 0] * vEq_uTerm_yOp[i-1, j, 0, l]
            vEq_vTerm_ijkl = vEq_vTerm_xp1[k, 0] * vEq_vTerm_yOp[i+1, j, 0, l] + vEq_vTerm_x[k, 0] * vEq_vTerm_yOp[i, j, 0, l] + vEq_vTerm_xm1[k, 0] * vEq_vTerm_yOp[i-1, j, 0, l]
            vEq_pTerm_ijkl = vEq_pTerm_xp1[k, 0] * vEq_pTerm_yOp[i+1, j, 0, l] + vEq_pTerm_x[k, 0] * vEq_pTerm_yOp[i, j, 0, l] + vEq_pTerm_xm1[k, 0] * vEq_pTerm_yOp[i-1, j, 0, l]


            # P equation
            pEq_uTerm_ijkl = pEq_uTerm_xp1[k, 0] * pEq_uTerm_yOp[i+1, j, 0, l] + pEq_uTerm_x[k, 0] * pEq_uTerm_yOp[i, j, 0, l] + pEq_uTerm_xm1[k, 0] * pEq_uTerm_yOp[i-1, j, 0, l]
            pEq_vTerm_ijkl = pEq_vTerm_xp1[k, 0] * pEq_vTerm_yOp[i+1, j, 0, l] + pEq_vTerm_x[k, 0] * pEq_vTerm_yOp[i, j, 0, l] + pEq_vTerm_xm1[k, 0] * pEq_vTerm_yOp[i-1, j, 0, l]
            pEq_pTerm_ijkl = pEq_pTerm_xp1[k, 0] * pEq_pTerm_yOp[i+1, j, 0, l] + pEq_pTerm_x[k, 0] * pEq_pTerm_yOp[i, j, 0, l] + pEq_pTerm_xm1[k, 0] * pEq_pTerm_yOp[i-1, j, 0, l]
  
            for p in range(1, spacePolynOrder): 
              # U equation
              uEq_uTerm_ijkl += uEq_uTerm_xp1[k, p] * uEq_uTerm_yOp[i+1, j, p, l] + uEq_uTerm_x[k, p] * uEq_uTerm_yOp[i, j, p, l] + uEq_uTerm_xm1[k, p] * uEq_uTerm_yOp[i-1, j, p, l]
              # uEq_vTerm_ijkl += uEq_vTerm_xp1[k, p] * uEq_vTerm_yOp[i+1, j, p, l] + uEq_vTerm_x[k, p] * uEq_vTerm_yOp[i, j, p, l] + uEq_vTerm_xm1[k, p] * uEq_vTerm_yOp[i-1, j, p, l]
              uEq_pTerm_ijkl += uEq_pTerm_xp1[k, p] * uEq_pTerm_yOp[i+1, j, p, l] + uEq_pTerm_x[k, p] * uEq_pTerm_yOp[i, j, p, l] + uEq_pTerm_xm1[k, p] * uEq_pTerm_yOp[i-1, j, p, l]
  
  
              # V equation
              # vEq_uTerm_ijkl += vEq_uTerm_xp1[k, p] * vEq_uTerm_yOp[i+1, j, p, l] + vEq_uTerm_x[k, p] * vEq_uTerm_yOp[i, j, p, l] + vEq_uTerm_xm1[k, p] * vEq_uTerm_yOp[i-1, j, p, l]
              vEq_vTerm_ijkl += vEq_vTerm_xp1[k, p] * vEq_vTerm_yOp[i+1, j, p, l] + vEq_vTerm_x[k, p] * vEq_vTerm_yOp[i, j, p, l] + vEq_vTerm_xm1[k, p] * vEq_vTerm_yOp[i-1, j, p, l]
              vEq_pTerm_ijkl += vEq_pTerm_xp1[k, p] * vEq_pTerm_yOp[i+1, j, p, l] + vEq_pTerm_x[k, p] * vEq_pTerm_yOp[i, j, p, l] + vEq_pTerm_xm1[k, p] * vEq_pTerm_yOp[i-1, j, p, l]
  
  
              # P equation
              pEq_uTerm_ijkl += pEq_uTerm_xp1[k, p] * pEq_uTerm_yOp[i+1, j, p, l] + pEq_uTerm_x[k, p] * pEq_uTerm_yOp[i, j, p, l] + pEq_uTerm_xm1[k, p] * pEq_uTerm_yOp[i-1, j, p, l]
              pEq_vTerm_ijkl += pEq_vTerm_xp1[k, p] * pEq_vTerm_yOp[i+1, j, p, l] + pEq_vTerm_x[k, p] * pEq_vTerm_yOp[i, j, p, l] + pEq_vTerm_xm1[k, p] * pEq_vTerm_yOp[i-1, j, p, l]
              pEq_pTerm_ijkl += pEq_pTerm_xp1[k, p] * pEq_pTerm_yOp[i+1, j, p, l] + pEq_pTerm_x[k, p] * pEq_pTerm_yOp[i, j, p, l] + pEq_pTerm_xm1[k, p] * pEq_pTerm_yOp[i-1, j, p, l]


            ### ASSEMBLING
            mass_q[i, j, k, l, XVEL] = uEq_uTerm_ijkl + uEq_pTerm_ijkl
            mass_q[i, j, k, l, YVEL] = vEq_vTerm_ijkl + vEq_pTerm_ijkl
            mass_q[i, j, k, l, PRES] = pEq_uTerm_ijkl + pEq_vTerm_ijkl + pEq_pTerm_ijkl

    return mass_q



####################################################################################################################

#                                      INDIVIDUAL OPERATORS : THE BASIC ONES                                       #

####################################################################################################################

# LES OPERATEURS SONT DECOMPOSES EN 3 : UN QUI AGIT EN +1, UN AUTRE EN 0 ET LE DERNIER EN -1
# [i+1 coeffs], [i coeffs], [i-1 coeffs]
def getBasicLagElementsStandardOperators(spacePolynOrder):
    # STANDARDS OPERATORS
    if spacePolynOrder == 1:
      ### P1 BASIC LAGRANGE OPERATORS
      mass = np.array([[[1]], [[4]], [[1]]], dtype=float) / 6.
      left_der = np.array([[[-1]], [[0]], [[1]]], dtype=float) / 2.
      right_der = - left_der
      second_der = np.array([[[-1]], [[2]], [[-1]]], dtype=float)

    elif spacePolynOrder == 2:
      ### P2 BASIC LAGRANGE OPERATORS
      mass = np.array([[[- 1, 0], [2, 0]], [[8, 2], [2, 16]], [[-1, 2], [0, 0]]], dtype=float) / 30.
      left_der = np.array([[[1, 0], [-4, 0]], [[0, -4], [4, 0]], [[-1, 4], [0, 0]]], dtype=float) / 6.
      right_der = - left_der
      second_der = np.array([[[1, 0], [-8, 0]], [[14, -8], [-8, 16]], [[1, -8], [0, 0]]], dtype=float) / 3.

    elif spacePolynOrder == 3:
      ### P3 BASIC LAGRANGE OPERATORS
      mass = np.array([[[19, 0, 0], [-36, 0, 0], [99, 0, 0]], [[256, 99, -36], [99, 648, -81], [-36, -81, 648]], [[19, -36, 99], [0, 0, 0], [0, 0, 0]]], dtype=float) / 1680.
      left_der = np.array([[[-7, 0, 0], [24, 0, 0], [-57, 0, 0]], [[0, -57, 24], [57, 0, -81], [-24, 81, 0]], [[7, -24, 57], [0, 0, 0], [0, 0, 0]]], dtype=float) / 80.
      right_der = - left_der
      second_der = np.array([[[-13, 0, 0], [54, 0, 0], [-189, 0, 0]], [[296, -189, 54], [-189, 432, -297], [54, -297, 432]], [[-13, 54, -189], [0, 0, 0], [0, 0, 0]]], dtype=float) / 40.

    else :
      raise Exception("getBasicLagElementsStandardOperators : operators not implemented yet")
    

    return mass, left_der, right_der, second_der



def getLGLoElementsStandardOperators(spacePolynOrder):
    # STANDARDS OPERATORS
    if spacePolynOrder == 1 or spacePolynOrder == 2 :
      return getBasicLagElementsStandardOperators(spacePolynOrder)
    
    elif spacePolynOrder == 3:
      ### P3 LGLo OPERATORS
      mass = np.array([[[1, 0, 0], [-sqrt(5.), 0, 0], [sqrt(5.), 0, 0]] \
                       , [[12, sqrt(5.), -sqrt(5.)], [sqrt(5.), 30., 5.], [-sqrt(5), 5., 30.]] \
                       , [[1, -sqrt(5.), sqrt(5.)], [0, 0, 0], [0, 0, 0]]] \
                       , dtype=float) / 84.

      left_der = np.array([[[-2, 0, 0], [-5. + 5.*sqrt(5), 0, 0], [-5. - 5.*sqrt(5), 0, 0]] \
                           , [[0, -5. - 5.*sqrt(5), -5. + 5.*sqrt(5)], [5. + 5.*sqrt(5), 0, - 10.*sqrt(5)], [5. - 5.*sqrt(5), 10.*sqrt(5), 0]] \
                           , [[2., 5. - 5.*sqrt(5), 5. + 5.*sqrt(5)], [0, 0, 0], [0, 0, 0]]] \
                           , dtype=float) / 24.
      
      right_der = - left_der
      second_der = np.array([[[-2, 0, 0], [15.*sqrt(5) - 25, 0, 0], [-15.*sqrt(5) - 25, 0, 0]] \
                             , [[104, -15.*sqrt(5) - 25, 15.*sqrt(5) - 25], [-15.*sqrt(5) - 25, 100, -50], [15.*sqrt(5) - 25, -50, 100]] \
                             , [[-2, 15.*sqrt(5) - 25, -15.*sqrt(5) - 25], [0, 0, 0], [0, 0, 0]]] \
                             , dtype=float) / 12.

    else :
      raise Exception("getLGLoElementsStandardOperators : operators not implemented yet")
    

    return mass, left_der, right_der, second_der



def getQuadrLGLoElementsStandardOperators(spacePolynOrder):
    # STANDARDS OPERATORS WITH QUADRATURE : EVERYTHING IS UNCHANGED EXCEPT THE MASS : BECOMES THE LUMPED VERSION
    _, left_der, right_der, second_der = getLGLoElementsStandardOperators(spacePolynOrder)

    if spacePolynOrder == 1 :
      diag_entries = np.array([1], dtype=float)
    elif spacePolynOrder == 2 :
      diag_entries = np.array([1, 2], dtype=float) / 3.
    elif spacePolynOrder == 3 :
      diag_entries = np.array([2, 5, 5], dtype=float) / 12.
    else :
      raise Exception("getLGLoElementsStandardOperators : operators not implemented yet")

    mass = np.array([np.zeros((spacePolynOrder, spacePolynOrder)), np.diag(diag_entries), np.zeros((spacePolynOrder, spacePolynOrder))], dtype = float)
    

    return mass, left_der, right_der, second_der


####################################################################################################################

#                                   INDIVIDUAL OPERATORS : THE HIGHEST ACCUARCY                                    #

####################################################################################################################

# LES OPERATEURS SONT DECOMPOSES EN 3 : UN QUI AGIT EN +1, UN AUTRE EN 0 ET LE DERNIER EN -1
# [i+1 coeffs], [i coeffs], [i-1 coeffs]
def getBasicLagElementsHighestAccuracyOperators(spacePolynOrder):
    # STANDARDS OPERATORS
  
    if spacePolynOrder == 1:
      ### P1 BASIC LAGRANGE OPERATORS
      mass = np.array([[[1]], [[4]], [[1]]], dtype=float) / 6.
      left_der = np.array([[[-1]], [[0]], [[1]]], dtype=float) / 2.
      right_der = - left_der
      second_der = np.array([[[-1]], [[2]], [[-1]]], dtype=float)

    elif spacePolynOrder == 2:
      ### P2 BASIC LAGRANGE HIGHEST ACCURACY OPERATORS
      mass = np.array([[[- 1, 0], [2, 0]], [[8, 2], [2, 16]], [[-1, 2], [0, 0]]], dtype=float) / 30.
      left_der = np.array([[[1, 2], [-58, 2]], [[-20, -32], [88, -20]], [[-13, 62], [2, -14]]], dtype=float) / 90.
      right_der = - left_der
      second_der = np.array([[[17, 0], [-112, -2]], [[222, -128], [-112, 228]], [[17, -128], [0, -2]]], dtype=float) / 45.

    else :
      raise Exception("getBasicLagElementsStandardOperators : operators not implemented yet")
    

    return mass, left_der, right_der, second_der




# LES OPERATEURS SONT DECOMPOSES EN 3 : UN QUI AGIT EN +1, UN AUTRE EN 0 ET LE DERNIER EN -1
# [i+1 coeffs], [i coeffs], [i-1 coeffs]
def getQuadrLGLoElementsHighestAccuracyOperators(spacePolynOrder):
    # STANDARDS OPERATORS
  
    if spacePolynOrder == 1:
      ### P1 BASIC LAGRANGE OPERATORS
      mass = np.array([[[1]], [[4]], [[1]]], dtype=float) / 6.
      left_der = np.array([[[-1]], [[0]], [[1]]], dtype=float) / 2.
      right_der = - left_der
      second_der = np.array([[[-1]], [[2]], [[-1]]], dtype=float)

    elif spacePolynOrder == 2:
      ### P2 BASIC LAGRANGE HIGHEST ACCURACY OPERATORS
      mass = np.array([[[0, 0], [0, 0]], [[1, 0], [0, 2]], [[0, 0], [0, 0]]], dtype=float) / 3.
      left_der = np.array([[[15, -2], [-60, 6]], [[20, -60], [120, -40]], [[-3, 30], [4, -30]]], dtype=float) / 90.
      right_der = - left_der
      second_der = np.array([[[1, 0], [-32, 2]], [[30, -16], [-32, 60]], [[1, -16], [0, 2]]], dtype=float) / 9.

    else :
      raise Exception("getBasicLagElementsStandardOperators : operators not implemented yet")
    

    return mass, left_der, right_der, second_der



####################################################################################################################

#                                  INDIVIDUAL OPERATORS : THE GLOBAL FLUX ONES                                     #

####################################################################################################################

# LES OPERATEURS SONT DECOMPOSES EN 3 : UN QUI AGIT EN +1, UN AUTRE EN 0 ET LE DERNIER EN -1
# [i+1 coeffs], [i coeffs], [i-1 coeffs]

def getQuadrLGLoElementsGlobalFluxOperators(spacePolynOrder):
    # STANDARDS OPERATORS WITH QUADRATURE
    mass, left_der, right_der, second_der = getQuadrLGLoElementsStandardOperators(spacePolynOrder)


    # globalFlux operators computation :
    if spacePolynOrder == 1:
      ### P1 OPERATORS
      globalFlux_mass = np.array([[[1]], [[2]], [[1]]], dtype=float) / 4.
      globalFlux_derivative = np.array([[[-1]], [[0]], [[1]]], dtype=float) / 2.

    elif spacePolynOrder == 2:
      ### P2 OPERATORS
      globalFlux_mass = np.array([[[- 1, 0], [2, 0]], [[4, 2], [2, 8]], [[-1, 2], [0, 0]]], dtype=float) / 18.
      globalFlux_derivative = left_der

    elif spacePolynOrder == 3:
      ### P3 OPERATORS
      globalFlux_mass = np.array([[[1, 0, 0], [-sqrt(5.), 0, 0], [sqrt(5.), 0, 0]] \
                                  , [[6, sqrt(5.), -sqrt(5.)], [sqrt(5.), 15, 5], [-sqrt(5.), 5, 15]] \
                                  , [[1., -sqrt(5.), sqrt(5.)], [0, 0, 0], [0, 0, 0]]] \
                                  , dtype=float) / 48.
      globalFlux_derivative = np.array([[[-2, 0, 0], [-5. + 5.*sqrt(5.), 0, 0], [-5. - 5.*sqrt(5.), 0, 0]] \
                                        , [[0, -5. - 5.*sqrt(5.), -5. + 5.*sqrt(5.)], [5. + 5.*sqrt(5.), 0, - 10.*sqrt(5.)], [5. - 5.*sqrt(5.), 10.*sqrt(5.), 0]] \
                                        , [[2., 5. - 5.*sqrt(5.), 5. + 5.*sqrt(5.)], [0, 0, 0], [0, 0, 0]]] \
                                        , dtype=float) / 24.

    return mass, left_der, right_der, second_der, globalFlux_mass, globalFlux_derivative

####################################################################################################################

#                              SYSTEM MASS AND SYSTEM EVOLUTION OPERATORS ASSEMBLING                               #

####################################################################################################################

# SELECTOR, DEPENDING ON THE MODIFICATION CHOICE
def get_arbitrar_order_SUPG_weighted_evolution_operator_coeffs(basisChoice, modificationChoice, spacePolynOrder, dx, dy, alpha, h):
   if modificationChoice == "" or modificationChoice == "highest_accuracy" :
      return get_arbitrar_order_standard_SUPG_weighted_evolution_operator_coeffs(basisChoice, modificationChoice, spacePolynOrder, dx, dy, alpha, h)
   elif modificationChoice == "GlobalFlux" :
      return get_arbitrar_order_global_flux_SUPG_weighted_evolution_operator_coeffs(basisChoice, modificationChoice, spacePolynOrder, dx, dy, alpha, h)
   else :
      raise Exception("\n     get_arbitrar_order_SUPG_weighted_evolution_operator_coeffs : \n     The modifcation choice is unreckognized")


def get_arbitrar_order_SUPG_weighted_mass_operator_coeffs(basisChoice, modificationChoice, spacePolynOrder, dx, dy, alpha, h):
   if modificationChoice == "" or modificationChoice == "highest_accuracy" or modificationChoice == "GlobalFlux":
      return get_arbitrar_order_standard_SUPG_weighted_mass_operator_coeffs(basisChoice, modificationChoice, spacePolynOrder, dx, dy, alpha, h)
   


def get_arbitrar_order_standard_SUPG_weighted_evolution_operator_coeffs(basisChoice, modificationChoice, spacePolynOrder, dx, dy, alpha, h):
    evolCoeffs = np.zeros((20, 3, spacePolynOrder, spacePolynOrder), dtype=np.float64)

    if basisChoice == "basic" :
      if modificationChoice == "" :
        mass, left_der, right_der, second_der = getBasicLagElementsStandardOperators(spacePolynOrder)
      elif modificationChoice == "highest_accuracy" :
        mass, left_der, right_der, second_der = getBasicLagElementsHighestAccuracyOperators(spacePolynOrder)
      else :
        raise Exception("\n     get_arbitrar_order_standard_SUPG_weighted_evolution_operator_coeffs : \n     The modifcation choice is unreckognized")
      
    elif basisChoice == "LGLo" :
      mass, left_der, right_der, second_der = getLGLoElementsStandardOperators(spacePolynOrder)

    elif basisChoice == "quadrLGLo" :
      if modificationChoice == "" :
        mass, left_der, right_der, second_der = getQuadrLGLoElementsStandardOperators(spacePolynOrder)
      elif modificationChoice == "highest_accuracy" :
        mass, left_der, right_der, second_der = getQuadrLGLoElementsHighestAccuracyOperators(spacePolynOrder)
      else :
        raise Exception("\n     get_arbitrar_order_standard_SUPG_weighted_evolution_operator_coeffs : \n     The modifcation choice is unreckognized")
      

    else :
      raise Exception("\n     get_arbitrar_order_standard_SUPG_weighted_evolution_operator_coeffs : \n     The basis choice is unreckognized")


    # U EQUATION
    ### uEq_uTerm : dx / 2 * derivée seconde en x et masse en y
    evolCoeffs[0] = alpha * h * second_der / dx**2
    evolCoeffs[1] = mass

    ### uEq_vTerm : dx / 2 * derivée simple en x et derivée simple y
    evolCoeffs[2] = alpha * h * left_der / dx
    evolCoeffs[3] = right_der / dy

    ### uEq_pTerm : derivée simple en x et masse en y
    evolCoeffs[4] = right_der / dx
    evolCoeffs[5] = mass

    # V EQUATION
    ### vEq_uTerm : derivée simple en x et dy / 2 * derivée simple y
    evolCoeffs[6] = right_der / dx
    evolCoeffs[7] = alpha * h * left_der / dy

    ### vEq_vTerm : masse en x et dy / 2 * derivée seconde en y
    evolCoeffs[8] = mass
    evolCoeffs[9] = alpha * h * second_der / dy**2

    ### vEq_pTerm : masse en x et derivée simple en y
    evolCoeffs[10] = mass
    evolCoeffs[11] = right_der / dy

    # P EQUATION
    ### pEq_uTerm : derivée simple en x et masse en y
    evolCoeffs[12] = right_der / dx
    evolCoeffs[13] = mass

    ### pEq_vTerm : masse en x et derivée simple en y
    evolCoeffs[14] = mass
    evolCoeffs[15] = right_der / dy

    ### pEq_pTerms
    evolCoeffs[16] = alpha * h * second_der / dx**2
    evolCoeffs[17] = mass

    evolCoeffs[18] = mass
    evolCoeffs[19] = alpha * h * second_der / dy**2


    # LUMPED VERSION : on divise chaque ligne de chaque opérateur par la somme des coeff de la même ligne de la masse
    # C'est en fait cet opérateur qui apparaît dans l'algorithme
    for i in range(spacePolynOrder):
      somme_ligne_i_masse = np.sum(mass[:, i, :])
      evolCoeffs[:, :, i, :] = evolCoeffs[:, :, i, :] / somme_ligne_i_masse

    return evolCoeffs



# LES OPERATEURS SONT DECOMPOSES EN 3 : UN QUI AGIT EN +1, UN AUTRE EN 0 ET LE DERNIER EN -1
def get_arbitrar_order_standard_SUPG_weighted_mass_operator_coeffs(basisChoice, modificationChoice, spacePolynOrder, dx, dy, alpha, h):
    massCoeffs = np.zeros((18, 3, spacePolynOrder, spacePolynOrder))

    if basisChoice == "basic" :
      if modificationChoice == "" :
        mass, left_der = getBasicLagElementsStandardOperators(spacePolynOrder)[0:2]
      elif modificationChoice == "highest_accuracy" :
        mass, left_der = getBasicLagElementsHighestAccuracyOperators(spacePolynOrder)[0:2]
      else :
        raise Exception("\n     get_arbitrar_order_standard_SUPG_weighted_mass_operator_coeffs : \n     The modifcation choice is unreckognized")
      
    elif basisChoice == "LGLo" :
      mass, left_der = getLGLoElementsStandardOperators(spacePolynOrder)[0:2]

    elif basisChoice == "quadrLGLo" :
      if modificationChoice == "" :
        mass, left_der = getQuadrLGLoElementsStandardOperators(spacePolynOrder)[0:2]
      elif modificationChoice == "highest_accuracy" :
        mass, left_der = getQuadrLGLoElementsHighestAccuracyOperators(spacePolynOrder)[0:2]
      else :
        raise Exception("\n     get_arbitrar_order_standard_SUPG_weighted_mass_operator_coeffs : \n     The modifcation choice is unreckognized")
    
    else :
      raise Exception("\n     get_arbitrar_order_standard_SUPG_weighted_mass_operator_coeffs : \n     The basis choice is unreckognized")


    # U EQUATION
    ### uEq_uTerm : masses
    massCoeffs[0] = mass
    massCoeffs[1] = mass

    ### uEq_vTerm : rien

    ### uEq_pTerm : derivée simple en x et masse en y
    massCoeffs[4] = alpha * h * left_der / dx
    massCoeffs[5] = mass

    # V EQUATION
    ### vEq_uTerm : rien

    ### vEq_vTerm : masses
    massCoeffs[8] = mass
    massCoeffs[9] = mass

    ### vEq_pTerm : masse en x et derivée simple en y
    massCoeffs[10] = mass
    massCoeffs[11] = alpha * h * left_der / dy

    # P EQUATION
    ### pEq_uTerm : derivée simple en x et masse en y
    massCoeffs[12] = alpha * h * left_der / dx
    massCoeffs[13] = mass

    ### pEq_vTerm : masse en x et derivée simple en y
    massCoeffs[14] = mass
    massCoeffs[15] = alpha * h * left_der / dy

    ### pEq_pTerm
    massCoeffs[16] = mass
    massCoeffs[17] = mass


    # LUMPED VERSION : on divise chaque ligne de chaque opérateur par la somme des coeff de la même ligne de la masse
    # C'est en fait cet opérateur qui apparaît dans l'algorithme
    for i in range(spacePolynOrder):
      somme_ligne_i_masse = np.sum(mass[:, i, :])
      massCoeffs[:, :, i, :] = massCoeffs[:, :, i, :] / somme_ligne_i_masse

    return massCoeffs



def get_arbitrar_order_global_flux_SUPG_weighted_evolution_operator_coeffs(basisChoice, modificationChoice, spacePolynOrder, dx, dy, alpha, h):
    evolCoeffs = np.zeros((20, 3, spacePolynOrder, spacePolynOrder), dtype=np.float64)

    if basisChoice == "quadrLGLo" :
      mass, left_der, right_der, second_der, global_flux_mass, global_flux_derivative = getQuadrLGLoElementsGlobalFluxOperators(spacePolynOrder)
    else :
      raise Exception("\n     get_arbitrar_order_global_flux_SUPG_weighted_evolution_operator_coeffs : " \
      "\n     The basis choice is unreckognized or not implemented yet !")

    # U EQUATION
    ### uEq_uTerm : dx / 2 * derivée seconde en x et masse en y
    evolCoeffs[0] = alpha * h * second_der / dx**2
    evolCoeffs[1] = global_flux_mass

    ### uEq_vTerm : dx / 2 * derivée simple en x et derivée simple y
    evolCoeffs[2] = alpha * h * global_flux_derivative / dx
    evolCoeffs[3] = right_der / dy

    ### uEq_pTerm : derivée simple en x et masse en y
    evolCoeffs[4] = right_der / dx
    evolCoeffs[5] = mass

    # V EQUATION
    ### vEq_uTerm : derivée simple en x et dy / 2 * derivée simple y
    evolCoeffs[6] = right_der / dx
    evolCoeffs[7] = alpha * h * global_flux_derivative / dy

    ### vEq_vTerm : masse en x et dy / 2 * derivée seconde en y
    evolCoeffs[8] = global_flux_mass
    evolCoeffs[9] = alpha * h * second_der / dy**2

    ### vEq_pTerm : masse en x et derivée simple en y
    evolCoeffs[10] = mass
    evolCoeffs[11] = right_der / dy

    # P EQUATION
    ### pEq_uTerm : derivée simple en x et masse en y
    evolCoeffs[12] = right_der / dx
    evolCoeffs[13] = global_flux_mass

    ### pEq_vTerm : masse en x et derivée simple en y
    evolCoeffs[14] = global_flux_mass
    evolCoeffs[15] = right_der / dy

    ### pEq_pTerms
    evolCoeffs[16] = alpha * h * second_der / dx**2
    evolCoeffs[17] = mass

    evolCoeffs[18] = mass
    evolCoeffs[19] = alpha * h * second_der / dy**2


    # LUMPED VERSION : on divise chaque ligne de chaque opérateur par la somme des coeff de la même ligne de la masse
    # C'est en fait cet opérateur qui apparaît dans l'algorithme
    for i in range(spacePolynOrder):
      somme_ligne_i_masse = np.sum(mass[:, i, :])
      evolCoeffs[:, :, i, :] = evolCoeffs[:, :, i, :] / somme_ligne_i_masse

    return evolCoeffs
