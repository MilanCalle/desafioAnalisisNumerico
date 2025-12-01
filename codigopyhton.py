import numpy as np
import matplotlib.pyplot as plt
from math import sin, cos, exp

# Definición de las funciones y sus derivadas para los 4 ejercicios

def f1(x):
    return x**3 - exp(0.8*x) - 20

def df1(x):
    return 3*x**2 - 0.8*exp(0.8*x)

def f2(x):
    return 3*sin(0.5*x) - 0.5*x + 2

def df2(x):
    return 1.5*cos(0.5*x) - 0.5

def f3(x):
    return x**3 - x**2 * exp(-0.5*x) - 3*x + 1

def df3(x):
    return 3*x**2 - 2*x*exp(-0.5*x) + 0.5*x**2*exp(-0.5*x) - 3

def f4(x):
    return cos(x)**2 - 0.5*x*exp(0.3*x) + 5

def df4(x):
    return -2*cos(x)*sin(x) - 0.5*exp(0.3*x)*(1 + 0.3*x)

# Método de Bisección
def biseccion(f, a, b, tol=1e-7, max_iter=100):
    if f(a) * f(b) >= 0:
        raise ValueError("La función debe tener signos opuestos en los extremos del intervalo.")
    
    results = []
    for i in range(max_iter):
        m = (a + b) / 2
        fm = f(m)
        error = abs(b - a) / 2
        
        results.append({
            'iter': i,
            'a': a,
            'b': b,
            'm': m,
            'f_a': f(a),
            'f_b': f(b),
            'f_m': fm,
            'error': error
        })
        
        if error < tol or fm == 0:
            break
            
        if f(a) * fm < 0:
            b = m
        else:
            a = m
    
    return results, m

# Método de Newton-Raphson
def newton_raphson(f, df, x0, tol=1e-7, max_iter=100):
    results = []
    x_n = x0
    
    for i in range(max_iter):
        f_xn = f(x_n)
        df_xn = df(x_n)
        
        if df_xn == 0:
            raise ValueError("Derivada cero. No se puede continuar.")
            
        x_next = x_n - f_xn / df_xn
        error = abs(x_next - x_n)
        
        results.append({
            'iter': i,
            'x_n': x_n,
            'f_x_n': f_xn,
            'df_x_n': df_xn,
            'x_next': x_next,
            'error': error
        })
        
        if error < tol:
            break
            
        x_n = x_next
    
    return results, x_n

# Método de la Secante
def secante(f, x0, x1, tol=1e-7, max_iter=100):
    results = []
    x_prev = x0
    x_curr = x1
    
    for i in range(max_iter):
        f_prev = f(x_prev)
        f_curr = f(x_curr)
        
        if f_curr - f_prev == 0:
            raise ValueError("División por cero en el método de la secante.")
            
        x_next = x_curr - f_curr * (x_curr - x_prev) / (f_curr - f_prev)
        error = abs(x_next - x_curr)
        
        results.append({
            'iter': i,
            'x_prev': x_prev,
            'x_curr': x_curr,
            'f_prev': f_prev,
            'f_curr': f_curr,
            'x_next': x_next,
            'error': error
        })
        
        if error < tol:
            break
            
        x_prev = x_curr
        x_curr = x_next
    
    return results, x_curr

# Función para graficar la función y la raíz encontrada
def plot_function_and_root(f, root, x_min, x_max, title=""):
    x = np.linspace(x_min, x_max, 400)
    y = [f(xi) for xi in x]
    
    plt.figure(figsize=(10, 6))
    plt.plot(x, y, label='f(x)')
    plt.axhline(0, color='black', linewidth=0.5)
    plt.axvline(root, color='red', linestyle='--', label=f'Raíz ≈ {root:.6f}')
    plt.title(title)
    plt.xlabel('x')
    plt.ylabel('f(x)')
    plt.legend()
    plt.grid(True)
    plt.show()

# Ejecución para los 4 ejercicios

print("="*50)
print("EJERCICIO 1: x^3 - e^(0.8x) = 20")
print("="*50)

# Bisección
results_bis, root_bis = biseccion(f1, 0, 8, tol=1e-4)
print("\n--- BISECCIÓN ---")
for r in results_bis[-5:]: # Mostrar últimas 5 iteraciones
    print(f"Iter {r['iter']}: m={r['m']:.6f}, error={r['error']:.6f}")

# Newton-Raphson
results_nr, root_nr = newton_raphson(f1, df1, 3, tol=1e-4)
print("\n--- NEWTON-RAPHSON ---")
for r in results_nr[-5:]:
    print(f"Iter {r['iter']}: x_next={r['x_next']:.6f}, error={r['error']:.6f}")

# Secante
results_sec, root_sec = secante(f1, 3, 4, tol=1e-4)
print("\n--- SECANTE ---")
for r in results_sec[-5:]:
    print(f"Iter {r['iter']}: x_next={r['x_next']:.6f}, error={r['error']:.6f}")

plot_function_and_root(f1, root_bis, 0, 8, "Ejercicio 1: Raíz encontrada")

print(f"\nRaíz final (Bisección): {root_bis:.8f}")
print(f"Raíz final (Newton-Raphson): {root_nr:.8f}")
print(f"Raíz final (Secante): {root_sec:.8f}")

# Repetir para los otros ejercicios...
# Ejercicio 2
print("\n" + "="*50)
print("EJERCICIO 2: 3sin(0.5x) - 0.5x + 2 = 0")
print("="*50)

results_bis2, root_bis2 = biseccion(f2, 4, 7, tol=1e-7)
results_nr2, root_nr2 = newton_raphson(f2, df2, 6, tol=1e-7)
results_sec2, root_sec2 = secante(f2, 5.5, 6, tol=1e-7)

print(f"\nRaíz final (Bisección): {root_bis2:.8f}")
print(f"Raíz final (Newton-Raphson): {root_nr2:.8f}")
print(f"Raíz final (Secante): {root_sec2:.8f}")

plot_function_and_root(f2, root_bis2, 4, 7, "Ejercicio 2: Raíz encontrada")

# Ejercicio 3 (raíz negativa)
print("\n" + "="*50)
print("EJERCICIO 3: x^3 - x^2*e^(-0.5x) - 3x = -1 (raíz negativa)")
print("="*50)

results_bis3, root_bis3 = biseccion(f3, -1.5, -1.1, tol=1e-7)
print(f"\nRaíz final (Bisección): {root_bis3:.8f}")

plot_function_and_root(f3, root_bis3, -1.5, -1.1, "Ejercicio 3: Raíz negativa")

# Ejercicio 4
print("\n" + "="*50)
print("EJERCICIO 4: cos²(x) - 0.5x*e^(0.3x) + 5 = 0")
print("="*50)

results_bis4, root_bis4 = biseccion(f4, 2.5, 5, tol=1e-7)
print(f"\nRaíz final (Bisección): {root_bis4:.8f}")

plot_function_and_root(f4, root_bis4, 2.5, 5, "Ejercicio 4: Raíz encontrada")
