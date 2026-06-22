import numpy as np

def soft_thresholding(y, p):
    """
    Applies the soft thresholding operator to the input y.
    
    """
    return np.sign(y) * np.maximum(0, np.abs(y) - p)



def TV_l1(x):
    """
    Computes TV_{ell_1}(x) = g(A(x)).
    
    """
    
    ## A operator
    # horizontal differences (m x (n-1))
    p = x[:, :-1] - x[:, 1:]
    
    # vertical differences ((m-1) x n)
    q = x[:-1, :] - x[1:, :]
    
    ## g function applied on tupel (p,q)
    TV = np.sum(np.abs(p)) + np.sum(np.abs(q))
    
    return TV
        

def DPG1D(d, y0, lambd = 0.5, itmax = 200, tol = 10e-6, method = 'DPG'):
    """
    Applies the (fast) proximal gradient to find the minimizer of the problem
    
            min_x{   F(x) :=  ||x-d||_2^2 - lambda*||A(x)||_1    }   
            
    with A(x) = (x_1 - x_2, x_2 - x_3, ... , x_{n-1} - x_n)
                                            
                                            
    Parameters
    ----------
    d : 1darray (float)
        Noisy signal
        
    y0 : 1darray (float)
        Initial guess // Starting point of the (F)PG algorithm
        
    lambd : float, optional
            Determines the weight of the penalty term in problem (P)
        
    itmax : integer, optional
            Algorithm stops after this number of iterations
        
    tol : float, optional
            Gradient mapping based stopping criterion. The default is 10e-6.
        
    method : string, optional
            Determines if the PG or FPG method is applied. 

    Returns
    -------
    xk : 1darray (float)
        Denoised signal

    ErrGM : List of floats
            List of the norms of the gradient mapping     
    """
    
    if method != 'DPG' and method != 'FDPG':
        print('Error due to method =', method)
        print('Please select either DPG or FDPG.')
        return
    
    # List for the gradient mapping norm
    ErrGM = []
       
    # Upper bound L-Smoothness
    L = 4.0

    # Dimension
    n = np.shape(y0)[0]+1 
    
    # Matrix representation of A
    D = np.eye(n-1, n) - np.eye(n-1,n,k=1)
    DT = np.transpose(D) 
        
    # Initialize DPG // FDPG method
    yk = y0
    if method == 'FDPG':
        wk = y0
        tk = 1
    xk = np.zeros(DT.shape[0])
    
    # DPG Algorithm
    if method == 'DPG':
        for k in range(itmax):
            
            ###################################################################
            ###################################################################
            
            
            y_old = yk
            
            xk = DT.dot(yk) + d
            
            V = D.dot(xk)
            yk = yk - 1/4*V +1/4*soft_thresholding(V-4*yk, 4*lambd)
            
            
            ###################################################################
            ###################################################################
                
            # Gradient mapping based stopping criterion with L = 4
            criterion = np.linalg.norm(L*(y_old-yk))
            ErrGM.append(criterion)
            if criterion < tol:
                print('Gradient mapping based stopping criterion')
                return xk, ErrGM
            
            
    # FDPG Algorithm    
    if method == 'FDPG':
        for k in range(itmax):

            ###################################################################
            ###################################################################
            
            
            uk = DT.dot(wk) + d
            
            V = D.dot(uk)
            
            y_old = yk 

            yk = wk - 1/4*V + 1/4*soft_thresholding(V-4*wk, 4*lambd)
            
            t_old = tk
            
            tk = (1+np.sqrt(1+ 4*tk**2))/2
            
            wk = yk +((t_old-1)/tk)*(yk-y_old)
            
            
            ###################################################################
            ###################################################################
      
            # Gradient mapping based stopping criterion with L = 4
            criterion = np.linalg.norm(L*(y_old-yk))
            ErrGM.append(criterion)
            print(criterion)
            if criterion < tol:
                print('Gradient mapping based stopping criterion')
                # Compute primal iterate
                xk = DT.dot(yk) + d
                return xk, ErrGM
     
        # Compute primal iterate
        xk = DT.dot(yk) + d
    
    return xk, ErrGM
    

def DPG2D(D, lambd=1, itmax=500, tol = 10e-6, method = 'DPG'):
    """
    Applies the (fast) proximal gradient to find the minimizer of the problem
    
            min_x{  F(x) :=   ||x-d||_F^2 - lambda*TV(x)     }   
            
    with TV(x) being the l_1-based total variation function.
                                            
                                            
    Parameters
    ----------
    d : 2darray (float)
        Noisy image
        
    y0 : 2darray (float)
        Initial guess // Starting point of the (F)PG algorithm
        
    lambd : float, optional
            Determines the weight of the penalty term in problem (P)
        
    itmax : integer, optional
            Algorithm stops after this number of iterations
        
    tol : float, optional
        Gradient mapping based stopping criterion. The default is 10e-6.
        
    method : string, optional
            Determines if the PG or FPG method is applied. 

    Returns
    -------
    xk : 2darray (float)
        Denoised image
           
    ErrGM : List of floats
            List of the norms of the gradient mapping 
    """
    
    if method != 'DPG' and method != 'FDPG':
        print('Error due to method =', method)
        print('Please select either DPG or FDPG.')
        return
    
    # Initialize step size parameter
    L = 8.0
    
    # Get dimensions
    m, n = D.shape
    
    # Initialize dual variables with correct dimensions
    P_k = np.zeros((m, n-1))
    Q_k = np.zeros((m-1, n))
    
    dual_iterate = np.hstack([np.column_stack((P_k, np.zeros(m))), 
                              np.vstack((Q_k, np.zeros(n)))])
    
    if method == 'FDPG':
        P_tilde_k = np.zeros((m, n-1))
        Q_tilde_k = np.zeros((m-1, n))
        
    U_k = np.zeros((m, n))
    
    # Initialize t
    t_k = 1
    
    # Soft thresholding parameter
    tau = 8 * lambd
        
    # List for the gradient mapping norm
    ErrGM = []

    # DPG Algorithm
    if method == 'DPG':
        for k in range(itmax):
            print(f"Iteration {k+1}/{itmax}")
            
            
            ###################################################################
            ###################################################################
            X_k = np.zeros((m, n))
            
                    
            X_k = np.zeros((m, n))
            X_k[:, :-1] += P_k
            X_k[:-1, :] += Q_k
            X_k[:, 1:]  -= P_k
            X_k[1:, :]  -= Q_k
            X_k += D
            
            dual_iterate_old = dual_iterate
            
            # Update P 
            diff_P = X_k[:, :-1] - X_k[:, 1:]
            P_k = P_k - (1/8)*diff_P + (1/8)*soft_thresholding(diff_P - 8*P_k, tau)
            
            # Update Q 
            diff_Q = X_k[:-1, :] - X_k[1:, :]
            Q_k = Q_k - (1/8)*diff_Q + (1/8)*soft_thresholding(diff_Q - 8*Q_k, tau)
            
            dual_iterate = np.hstack([np.column_stack((P_k, np.zeros(m))), 
                                      np.vstack((Q_k, np.zeros(n)))])
                    
                    
            ###################################################################
            ###################################################################
                
            # Gradient mapping based stopping criterion with L = 8
            criterion = np.linalg.norm(L*(dual_iterate_old - dual_iterate))
            ErrGM.append(criterion)
            if criterion < tol:
                print('Gradient mapping based stopping criterion')
                return X_k, ErrGM
            
        
    # FDPG Method

    if method == 'FDPG':
        for k in range(itmax):
            print(f"Iteration {k+1}/{itmax}")
            
            
            ###################################################################
            ###################################################################
            U_k = np.zeros((m, n))
            
            U_k[:, :-1] += P_tilde_k          
            U_k[:-1, :] += Q_tilde_k
            U_k[:, 1:]  -= P_tilde_k          
            U_k[1:, :]  -= Q_tilde_k          
            U_k += D                          
    
            P_k_old, Q_k_old = P_k.copy(), Q_k.copy()
    
            ### Step (b): Update dual variables with soft thresholding
            # Update P
            diff_P = U_k[:, :-1] - U_k[:, 1:]
            P_k_new = P_tilde_k - (1/8)*diff_P + (1/8)*soft_thresholding(diff_P - 8*P_tilde_k, tau)
            # Update Q
            diff_Q = U_k[:-1, :] - U_k[1:, :]
            Q_k_new = Q_tilde_k - (1/8)*diff_Q + (1/8)*soft_thresholding(diff_Q - 8*Q_tilde_k, tau)
    
            
            # Update t
            t_k_new = (1 + np.sqrt(1 + 4 * t_k**2)) / 2
            
            # Update Momentum Coefficient
            momentum_coeff = (t_k - 1) / t_k_new
            
            P_tilde_k = P_k_new + momentum_coeff * (P_k_new - P_k_old)
            Q_tilde_k = Q_k_new + momentum_coeff * (Q_k_new - Q_k_old)
    
            # Prepare stopping criterion check
            dual_iterate_old = dual_iterate
            P_k, Q_k, t_k = P_k_new, Q_k_new, t_k_new
            
            dual_iterate = np.hstack([np.column_stack((P_k, np.zeros((m, 1)))), 
                                      np.vstack((Q_k, np.zeros((1, n))))])
            
            ### Check stopping criterion
            # Gradient mapping based stopping criterion
            criterion = np.linalg.norm(L * (dual_iterate_old - dual_iterate))
            ErrGM.append(criterion)
            if criterion < tol:
                print(f"Converged at iteration {k+1}")
                break
    
    ### If Algorithm did not stop (break) early
    # Final Primal Iterate Calculation
    X_k = np.zeros((m, n))
    X_k[:, :-1] += P_k
    X_k[:-1, :] += Q_k
    X_k[:, 1:]  -= P_k
    X_k[1:, :]  -= Q_k
    X_k += D
    
    return X_k, ErrGM