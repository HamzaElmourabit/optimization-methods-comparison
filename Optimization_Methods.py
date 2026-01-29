import numpy as np
import matplotlib.pyplot as plt
import time

# ==================== FONCTIONS TESTS 3D ====================

def rosenbrock_3d(x):
    """Rosenbrock 3D: sum_{i=1}^{2} [100(x_{i+1}-x_i^2)^2 + (1-x_i)^2]"""
    return (100*(x[1] - x[0]**2)**2 + (1 - x[0])**2 + 
            100*(x[2] - x[1]**2)**2 + (1 - x[1])**2)

def rosenbrock_3d_grad(x):
    """Gradient de Rosenbrock 3D"""
    g = np.zeros(3)
    g[0] = -400*x[0]*(x[1] - x[0]**2) - 2*(1 - x[0])
    g[1] = 200*(x[1] - x[0]**2) - 400*x[1]*(x[2] - x[1]**2) - 2*(1 - x[1])
    g[2] = 200*(x[2] - x[1]**2)
    return g

def rosenbrock_3d_hess(x):
    """Hessienne de Rosenbrock 3D"""
    H = np.zeros((3, 3))
    H[0, 0] = 1200*x[0]**2 - 400*x[1] + 2
    H[0, 1] = -400*x[0]
    H[1, 0] = -400*x[0]
    H[1, 1] = 200 + 1200*x[1]**2 - 400*x[2] + 2
    H[1, 2] = -400*x[1]
    H[2, 1] = -400*x[1]
    H[2, 2] = 200
    return H


def himmelblau_3d(x):
    """Himmelblau 3D: (x^2+y-11)^2 + (x+y^2-7)^2 + z^2"""
    return (x[0]**2 + x[1] - 11)**2 + (x[0] + x[1]**2 - 7)**2 + x[2]**2

def himmelblau_3d_grad(x):
    """Gradient de Himmelblau 3D"""
    g = np.zeros(3)
    g[0] = 4*x[0]*(x[0]**2 + x[1] - 11) + 2*(x[0] + x[1]**2 - 7)
    g[1] = 2*(x[0]**2 + x[1] - 11) + 4*x[1]*(x[0] + x[1]**2 - 7)
    g[2] = 2*x[2]
    return g

def himmelblau_3d_hess(x):
    """Hessienne de Himmelblau 3D"""
    H = np.zeros((3, 3))
    H[0, 0] = 12*x[0]**2 + 4*x[1] - 42
    H[0, 1] = 4*x[0] + 4*x[1]
    H[1, 0] = 4*x[0] + 4*x[1]
    H[1, 1] = 12*x[1]**2 + 4*x[0] - 26
    H[2, 2] = 2
    return H


def beale_3d(x):
    """Beale 3D: (1.5-x+xy)^2 + (2.25-x+xy^2)^2 + (2.625-x+xy^3)^2 + z^2"""
    return ((1.5 - x[0] + x[0]*x[1])**2 + 
            (2.25 - x[0] + x[0]*x[1]**2)**2 + 
            (2.625 - x[0] + x[0]*x[1]**3)**2 + 
            x[2]**2)

def beale_3d_grad(x):
    """Gradient de Beale 3D"""
    t1 = 1.5 - x[0] + x[0]*x[1]
    t2 = 2.25 - x[0] + x[0]*x[1]**2
    t3 = 2.625 - x[0] + x[0]*x[1]**3
    
    g = np.zeros(3)
    g[0] = 2*t1*(-1+x[1]) + 2*t2*(-1+x[1]**2) + 2*t3*(-1+x[1]**3)
    g[1] = 2*t1*x[0] + 2*t2*2*x[0]*x[1] + 2*t3*3*x[0]*x[1]**2
    g[2] = 2*x[2]
    return g

def beale_3d_hess(x):
    """Hessienne de Beale 3D (approximation numérique)"""
    n = len(x)
    H = np.zeros((n, n))
    eps = 1e-8
    g0 = beale_3d_grad(x)
    
    for i in range(n):
        x_plus = x.copy()
        x_plus[i] += eps
        g_plus = beale_3d_grad(x_plus)
        H[:, i] = (g_plus - g0) / eps
    
    return (H + H.T) / 2




# ==================== MÉTHODES D'OPTIMISATION ====================

def gradient_conjugue(func, grad, x0, max_iter=2000, tol=1e-6):
    """Méthode du gradient conjugué (Fletcher-Reeves) améliorée"""
    x = x0.copy()
    g = grad(x)
    d = -g
    
    history = {'x': [x.copy()], 'f': [func(x)], 'iter': 0, 'time': 0}
    start_time = time.time()
    
    for k in range(max_iter):
        # Recherche linéaire (Armijo) robuste
        alpha = 1.0
        c1 = 1e-4
        rho = 0.5
        max_backtrack = 60
        backtrack_count = 0
        
        # Vérifier que d est une direction de descente
        grad_dot_d = np.dot(g, d)
        if grad_dot_d >= 0:
            d = -g
            grad_dot_d = np.dot(g, d)
        
        f_current = func(x)
        
        # Recherche linéaire avec protection
        while backtrack_count < max_backtrack:
            x_new = x + alpha * d
            f_new = func(x_new)
            
            if f_new <= f_current + c1 * alpha * grad_dot_d:
                break
            
            alpha *= rho
            backtrack_count += 1
        
        # Si recherche linéaire échoue, faire un petit pas dans direction gradient
        if backtrack_count >= max_backtrack:
            alpha = 1e-10
            x_new = x - alpha * g
        
        g_new = grad(x_new)
        
        # Critère d'arrêt
        if np.linalg.norm(g_new) < tol:
            history['x'].append(x_new.copy())
            history['f'].append(func(x_new))
            history['iter'] = k + 1
            history['time'] = time.time() - start_time
            return x_new, history
        
        # Formule de Fletcher-Reeves avec reset périodique
        beta = np.dot(g_new, g_new) / (np.dot(g, g) + 1e-10)
        
        # Reset périodique (tous les n itérations) ou si beta est trop grand
        if (k + 1) % len(x) == 0 or beta > 10:
            d = -g_new
        else:
            d = -g_new + beta * d
        
        x = x_new
        g = g_new
        
        history['x'].append(x.copy())
        history['f'].append(func(x))
    
    history['iter'] = max_iter
    history['time'] = time.time() - start_time
    return x, history


def methode_newton(func, grad, hess, x0, max_iter=1000, tol=1e-6):
    """Méthode de Newton avec régularisation améliorée"""
    x = x0.copy()
    
    history = {'x': [x.copy()], 'f': [func(x)], 'iter': 0, 'time': 0}
    start_time = time.time()
    
    for k in range(max_iter):
        g = grad(x)
        H = hess(x)
        
        # Critère d'arrêt
        if np.linalg.norm(g) < tol:
            history['iter'] = k
            history['time'] = time.time() - start_time
            return x, history
        
        # Régularisation de la Hessienne (méthode de Levenberg-Marquardt)
        try:
            eigvals = np.linalg.eigvalsh(H)
            min_eigval = np.min(eigvals)
            
            # Si Hessienne non définie positive, régulariser
            if min_eigval < 1e-6:
                lambda_reg = max(1e-4, -2 * min_eigval)
                H_reg = H + lambda_reg * np.eye(len(x))
            else:
                H_reg = H
            
            # Résoudre système linéaire
            d = -np.linalg.solve(H_reg, g)
            
        except np.linalg.LinAlgError:
            # Fallback au gradient en cas d'échec
            d = -g
        
        # Vérifier que c'est une direction de descente
        if np.dot(g, d) >= 0:
            d = -g
        
        # Recherche linéaire (Armijo)
        alpha = 1.0
        c1 = 1e-4
        rho = 0.5
        f_current = func(x)
        max_backtrack = 50
        backtrack_count = 0
        
        while backtrack_count < max_backtrack:
            x_new = x + alpha * d
            if func(x_new) <= f_current + c1 * alpha * np.dot(g, d):
                break
            alpha *= rho
            backtrack_count += 1
        
        if backtrack_count >= max_backtrack:
            alpha = 1e-8
        
        x = x + alpha * d
        history['x'].append(x.copy())
        history['f'].append(func(x))
    
    history['iter'] = max_iter
    history['time'] = time.time() - start_time
    return x, history


# ==================== ÉVALUATION ET COMPARAISON ====================

def comparer_methodes():
    """Compare les deux méthodes sur différentes fonctions tests"""
    
    fonctions_tests = [
        # ===== FONCTIONS 3D =====
        {
            'nom': 'Rosenbrock 3D',
            'func': rosenbrock_3d,
            'grad': rosenbrock_3d_grad,
            'hess': rosenbrock_3d_hess,
            'x0': np.array([-1.2, 1.0, -0.5]),
            'optimal': np.array([1.0, 1.0, 1.0]),
            'dim': 3
        },
        {
            'nom': 'Himmelblau 3D',
            'func': himmelblau_3d,
            'grad': himmelblau_3d_grad,
            'hess': himmelblau_3d_hess,
            'x0': np.array([2.5, 2.5, 1.0]),  # Point initial amélioré
            'optimal': np.array([3.0, 2.0, 0.0]),
            'dim': 3
        },
        {
            'nom': 'Beale 3D',
            'func': beale_3d,
            'grad': beale_3d_grad,
            'hess': beale_3d_hess,
            'x0': np.array([1.0, 1.0, 2.0]),
            'optimal': np.array([3.0, 0.5, 0.0]),
            'dim': 3
        }
    ]
    
    print("="*90)
    print("COMPARAISON: GRADIENT CONJUGUE vs METHODE DE NEWTON")
    print("Fonctions: Rosenbrock, Himmelblau, Beale (3D)")
    print("="*90)
    
    resultats_globaux = []
    
    for test in fonctions_tests:
        print(f"\n{'='*90}")
        print(f"Fonction: {test['nom']} (Dimension: {test['dim']})")
        print(f"Point initial: {test['x0']}")
        print(f"Optimum theorique: {test['optimal']}")
        print(f"{'='*90}")
        
        # Gradient Conjugué
        x_gc, hist_gc = gradient_conjugue(
            test['func'], test['grad'], test['x0']
        )
        
        err_gc = np.linalg.norm(x_gc - test['optimal'])
        grad_norm_gc = np.linalg.norm(test['grad'](x_gc))
        
        print(f"\n{'GRADIENT CONJUGUE':^90}")
        print(f"  Solution trouvee: {x_gc}")
        print(f"  Valeur fonction: {test['func'](x_gc):.6e}")
        print(f"  Erreur position: {err_gc:.6e}")
        print(f"  Norme gradient: {grad_norm_gc:.6e}")
        print(f"  Iterations: {hist_gc['iter']}")
        print(f"  Temps (s): {hist_gc['time']:.6f}")
        
        resultats_gc = {
            'methode': 'Gradient Conjugue',
            'fonction': test['nom'],
            'iterations': hist_gc['iter'],
            'temps': hist_gc['time'],
            'erreur': err_gc,
            'f_val': test['func'](x_gc),
            'converge': grad_norm_gc < 1e-4
        }
        
        # Méthode de Newton
        x_n, hist_n = methode_newton(
            test['func'], test['grad'], test['hess'], test['x0']
        )
        
        err_n = np.linalg.norm(x_n - test['optimal'])
        grad_norm_n = np.linalg.norm(test['grad'](x_n))
        
        print(f"\n{'METHODE DE NEWTON':^90}")
        print(f"  Solution trouvee: {x_n}")
        print(f"  Valeur fonction: {test['func'](x_n):.6e}")
        print(f"  Erreur position: {err_n:.6e}")
        print(f"  Norme gradient: {grad_norm_n:.6e}")
        print(f"  Iterations: {hist_n['iter']}")
        print(f"  Temps (s): {hist_n['time']:.6f}")
        
        # Analyse comparative
        if err_n > 0.5:
            print(f"  [!] ATTENTION: Newton pourrait avoir converge vers un autre minimum")
        
        resultats_n = {
            'methode': 'Newton',
            'fonction': test['nom'],
            'iterations': hist_n['iter'],
            'temps': hist_n['time'],
            'erreur': err_n,
            'f_val': test['func'](x_n),
            'converge': grad_norm_n < 1e-4
        }
        
        resultats_globaux.extend([resultats_gc, resultats_n])
        
        # Visualisation
        visualiser_convergence(test, hist_gc, hist_n)
    
    # Tableau récapitulatif
    print(f"\n\n{'='*90}")
    print(f"{'TABLEAU RECAPITULATIF':^90}")
    print(f"{'='*90}")
    print(f"{'Fonction':<20} {'Methode':<20} {'Iter':<8} {'Temps(s)':<12} {'Erreur':<12} {'Conv?':<6}")
    print(f"{'-'*90}")
    for r in resultats_globaux:
        conv = 'OUI' if r['converge'] else 'NON'
        status = ''
        if r['erreur'] > 0.5:
            status = ' (!)'
        print(f"{r['fonction']:<20} {r['methode']:<20} {r['iterations']:<8} "
              f"{r['temps']:<12.6f} {r['erreur']:<12.2e}{status} {conv:<6}")
    
    # Analyse statistique
    print(f"\n{'='*90}")
    print(f"{'ANALYSE STATISTIQUE':^90}")
    print(f"{'='*90}")
    
    gc_results = [r for r in resultats_globaux if r['methode'] == 'Gradient Conjugue']
    n_results = [r for r in resultats_globaux if r['methode'] == 'Newton']
    
    gc_iter_moy = np.mean([r['iterations'] for r in gc_results])
    n_iter_moy = np.mean([r['iterations'] for r in n_results])
    
    gc_temps_moy = np.mean([r['temps'] for r in gc_results])
    n_temps_moy = np.mean([r['temps'] for r in n_results])
    
    gc_err_moy = np.mean([r['erreur'] for r in gc_results if r['erreur'] < 0.5])
    n_err_moy = np.mean([r['erreur'] for r in n_results if r['erreur'] < 0.5])
    
    print(f"\nGradient Conjugue:")
    print(f"  Iterations moyennes: {gc_iter_moy:.1f}")
    print(f"  Temps moyen: {gc_temps_moy:.6f} s")
    print(f"  Erreur moyenne (convergences reussies): {gc_err_moy:.2e}")
    
    print(f"\nNewton:")
    print(f"  Iterations moyennes: {n_iter_moy:.1f}")
    print(f"  Temps moyen: {n_temps_moy:.6f} s")
    print(f"  Erreur moyenne (convergences reussies): {n_err_moy:.2e}")
    
    print(f"\nRatio iterations (Newton/GC): {n_iter_moy/gc_iter_moy:.2f}")
    print(f"Ratio temps (Newton/GC): {n_temps_moy/gc_temps_moy:.2f}")


def visualiser_convergence(test, hist_gc, hist_n):
    """Visualise la convergence des méthodes"""
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    
    # Convergence de la fonction objectif
    axes[0].semilogy(hist_gc['f'], 'b-o', label='Gradient Conjugue', markersize=3, alpha=0.7)
    axes[0].semilogy(hist_n['f'], 'r-s', label='Newton', markersize=3, alpha=0.7)
    axes[0].set_xlabel('Iteration', fontsize=11)
    axes[0].set_ylabel('Valeur de la fonction (log)', fontsize=11)
    axes[0].set_title(f'Convergence - {test["nom"]}', fontsize=12, fontweight='bold')
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)
    
    # Evolution des coordonnées
    x_gc = np.array(hist_gc['x'])
    x_n = np.array(hist_n['x'])
    
    for i in range(test['dim']):
        axes[1].plot(range(len(x_gc)), x_gc[:, i], '-', 
                    label=f'x{i+1} (GC)', markersize=2, alpha=0.6, linewidth=1.5)
    
    for i in range(test['dim']):
        axes[1].plot(range(len(x_n)), x_n[:, i], '--', 
                    label=f'x{i+1} (Newton)', markersize=2, alpha=0.6, linewidth=1.5)
    
    for i in range(test['dim']):
        axes[1].axhline(y=test['optimal'][i], color='black', 
                       linestyle=':', alpha=0.4, linewidth=1)
    
    axes[1].set_xlabel('Iteration', fontsize=11)
    axes[1].set_ylabel('Valeur des coordonnees', fontsize=11)
    axes[1].set_title('Evolution des coordonnees', fontsize=12, fontweight='bold')
    axes[1].legend(fontsize=8, ncol=2, loc='best')
    axes[1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.show()


# ==================== EXÉCUTION ====================

if __name__ == "__main__":
    comparer_methodes()
