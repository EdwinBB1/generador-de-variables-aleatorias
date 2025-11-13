
#Transformada Inversa, para generar variables aleatorias 
#A base de un conjunto de números ri en (0,1).
#By: Edwin Barragán Barrios -- 12/11/2025

import tkinter as tk
from tkinter import ttk, filedialog, messagebox
import csv
import math
import random
from collections import Counter
from statistics import mean, variance, pstdev
import os

# matplotlib para graficar en la GUI
import matplotlib
matplotlib.use("TkAgg")
from matplotlib.figure import Figure
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg

#importar funciones generadoras del archivo gui_main.py
try:
    import gui_main 
    GUI_MAIN_AVAILABLE = True
except Exception:
    GUI_MAIN_AVAILABLE = False

# ---------------------------
# Funciones utilitarias
# ---------------------------

EPS = 1e-12  #para mapear 0 o 1 si aparecen

def corregir_u(u):
    """Mapear u si es exactamente 0 o 1."""
    if u <= 0.0:
        return EPS
    if u >= 1.0:
        return 1.0 - EPS
    return u

def cargar_ri_desde_csv(path):
    """Lee un CSV o TXT simple que contenga una columna de números en (0,1)."""
    res = []
    with open(path, newline='') as f:
        reader = csv.reader(f)
        for row in reader:
            if not row: 
                continue
            #toma la primera columna numérica de la fila
            try:
                val = float(row[0])
                res.append(val)
            except Exception:
                #busca en la fila alguna entrada que pueda parsearse
                for cell in row:
                    try:
                        val = float(cell)
                        res.append(val)
                        break
                    except Exception:
                        continue
    return res

def guardar_resultados_csv(path, ris, xs, distribucion, parametros):
    """Guarda CSV con columnas: ri, X, Distribución, parámetros (metadatos en header)."""
    with open(path, mode='w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow([f"Distribución: {distribucion}"])
        writer.writerow([f"Parámetros: {parametros}"])
        writer.writerow([])
        writer.writerow(["ri", "X"])
        for r, x in zip(ris, xs):
            writer.writerow([f"{r:.12g}", x])

# ---------------------------
# Aproximación inversa normal
# ---------------------------

def inv_normal_acklam(p):
    """Inverse CDF (quantile) for standard normal using Acklam approximation."""
    #Coeficientes (Acklam)
    a1 = -3.969683028665376e+01
    a2 = 2.209460984245205e+02
    a3 = -2.759285104469687e+02
    a4 = 1.383577518672690e+02
    a5 = -3.066479806614716e+01
    a6 = 2.506628277459239e+00

    b1 = -5.447609879822406e+01
    b2 = 1.615858368580409e+02
    b3 = -1.556989798598866e+02
    b4 = 6.680131188771972e+01
    b5 = -1.328068155288572e+01

    c1 = -7.784894002430293e-03
    c2 = -3.223964580411365e-01
    c3 = -2.400758277161838e+00
    c4 = -2.549732539343734e+00
    c5 = 4.374664141464968e+00
    c6 = 2.938163982698783e+00

    d1 = 7.784695709041462e-03
    d2 = 3.224671290700398e-01
    d3 = 2.445134137142996e+00
    d4 = 3.754408661907416e+00

    plow = 0.02425
    phigh = 1 - plow

    p = max(min(p, 1 - 1e-16), 1e-16)

    if p < plow:
        q = math.sqrt(-2 * math.log(p))
        x = (((((c1*q + c2)*q + c3)*q + c4)*q + c5)*q + c6) / \
            ((((d1*q + d2)*q + d3)*q + d4)*q + 1)
    elif p > phigh:
        q = math.sqrt(-2 * math.log(1 - p))
        x = -(((((c1*q + c2)*q + c3)*q + c4)*q + c5)*q + c6) / \
             ((((d1*q + d2)*q + d3)*q + d4)*q + 1)
    else:
        q = p - 0.5
        r = q * q
        x = (((((a1*r + a2)*r + a3)*r + a4)*r + a5)*r + a6) * q / \
            (((((b1*r + b2)*r + b3)*r + b4)*r + b5)*r + 1)
    return x

# ---------------------------
# Inversa por distribución
# ---------------------------

def inv_bernoulli(u, p):
    u = corregir_u(u)
    return 1 if u < p else 0

def inv_uniforme(u, a, b):
    u = corregir_u(u)
    return a + (b - a) * u

def inv_exponencial(u, lam):
    u = corregir_u(u)
    #F^-1(u) = -ln(1-u)/lambda  (equivalente a -ln(u)/lambda)
    return -math.log(1 - u) / lam

def inv_poisson(u, lam):
    """Genera un valor de Poisson por transformada inversa (algoritmo acumulativo)."""
    u = corregir_u(u)
    k = 0
    p = math.exp(-lam)
    F = p
    #Si u es muy pequeño puede retornarse 0 rápidamente
    while u > F:
        k += 1
        #actualizar p_k desde p_{k-1}: p_k = p_{k-1} * lam / k
        p = p * lam / k
        F += p
        #seguridad: si k crece mucho, usar aproximación normal
        if k > 100000:
            # fallback aproximado
            return max(0, int(random.gauss(lam, math.sqrt(lam))))
    return k

def inv_binomial(u, n, p):
    """Genera un valor binomial por transformada inversa (acumulando PMF)."""
    u = corregir_u(u)
    # p0 = (1-p)^n
    p_k = (1 - p) ** n
    F = p_k
    k = 0
    while u > F and k < n:
        k += 1
        #p_k = p_{k-1} * (n - (k - 1)) / k * p/(1-p)
        if (1 - p) == 0:
            # caso p == 1
            return n
        p_k = p_k * (n - (k - 1)) / k * (p / (1 - p))
        F += p_k
        #seguridad
        if k > 100000:
            break
    return k

def inv_normal(u, mu, sigma):
    u = corregir_u(u)
    z = inv_normal_acklam(u)
    return mu + sigma * z

#wrapper para generar N valores a partir de una lista r_list (si falta r se generan nuevos)
def generar_por_transformada(dist_name, parametros, r_list, N):
    """Dist_name: string; parametros: dict; r_list: lista de u en (0,1); N: int"""
    ris = []
    xs = []
    #si r_list tiene menos que N, generamos los faltantes con random.random()
    for i in range(N):
        if i < len(r_list):
            u = r_list[i]
        else:
            u = random.random()
        ris.append(u)
        if dist_name == "Bernoulli":
            x = inv_bernoulli(u, parametros['p'])
        elif dist_name == "Uniforme":
            x = inv_uniforme(u, parametros['a'], parametros['b'])
        elif dist_name == "Exponencial":
            x = inv_exponencial(u, parametros['lambda'])
        elif dist_name == "Poisson":
            x = inv_poisson(u, parametros['lambda'])
        elif dist_name == "Binomial":
            x = inv_binomial(u, parametros['n'], parametros['p'])
        elif dist_name == "Normal":
            x = inv_normal(u, parametros['mu'], parametros['sigma'])
        else:
            raise ValueError("Distribución desconocida")
        xs.append(x)
    return ris, xs

# ---------------------------
# GUI
# ---------------------------

class SimuladorApp(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("Simulador - Transformada Inversa")
        self.geometry("980x640")
        self.resizable(True, True)

        #variables de estado
        self.r_list = []   #ri cargados o generados
        self.ultimo_r_usado = []  #los r usados en la última generación (en orden)
        self.ultimo_x = []  #resultados X de la última ejecución

        #Top frame: selección y load
        top = ttk.Frame(self)
        top.pack(side="top", fill="x", padx=8, pady=6)

        #Botón cargar archivo
        ttk.Button(top, text="Cargar ri desde CSV/TXT", command=self.cargar_ri).pack(side="left", padx=6)
        ttk.Button(top, text="Generar ri (aleatorio)", command=self.generar_ri_random).pack(side="left", padx=6)

        #Mostrar cuántos ri hay cargados
        self.lbl_ri_info = ttk.Label(top, text="ri cargados: 0")
        self.lbl_ri_info.pack(side="left", padx=12)

        #Panel central para parámetros y controles
        main = ttk.Frame(self)
        main.pack(fill="both", expand=True, padx=8, pady=6)

        left = ttk.Frame(main)
        left.grid(row=0, column=0, sticky="nw", padx=(0,10))

        right = ttk.Frame(main)
        right.grid(row=0, column=1, sticky="ne")

        # --- PANEL IZQUIERDO: Selección distribución y parámetros ---
        ttk.Label(left, text="Selecciona distribución", font=("Helvetica", 12, "bold")).pack(anchor="w")
        self.dist_var = tk.StringVar()
        dist_combo = ttk.Combobox(left, values=["Bernoulli", "Uniforme", "Exponencial", "Poisson", "Binomial", "Normal"],
                                   textvariable=self.dist_var, state="readonly", width=20)
        dist_combo.pack(anchor="w", pady=(4,6))
        dist_combo.bind("<<ComboboxSelected>>", self.actualizar_parametros)

        #Frame dinámico para parámetros
        self.param_frame = ttk.Frame(left)
        self.param_frame.pack(anchor="w", pady=(4,8))

        #Cantidad de muestras
        cnt_frame = ttk.Frame(left)
        cnt_frame.pack(anchor="w", pady=(4,8))
        ttk.Label(cnt_frame, text="Número de muestras:").grid(row=0, column=0)
        self.entry_n = ttk.Entry(cnt_frame, width=8)
        self.entry_n.grid(row=0, column=1, padx=6)
        self.entry_n.insert(0, "100")

        #Botones de acción
        action_frame = ttk.Frame(left)
        action_frame.pack(anchor="w", pady=(6,8))
        ttk.Button(action_frame, text="Generar variables", command=self.generar_variables).grid(row=0, column=0, padx=4)
        ttk.Button(action_frame, text="Exportar CSV", command=self.exportar_csv).grid(row=0, column=1, padx=4)
        ttk.Button(action_frame, text="Limpiar resultados", command=self.limpiar_resultados).grid(row=0, column=2, padx=4)

        #Resultado: texto
        ttk.Label(left, text="Primeros resultados (muestra):", font=("Helvetica", 10, "bold")).pack(anchor="w", pady=(6,0))
        self.txt_result = tk.Text(left, width=60, height=12)
        self.txt_result.pack(pady=(4,6))

        # --- PANEL DERECHO: Estadísticas y gráfica ---
        ttk.Label(right, text="Estadísticas y gráfico", font=("Helvetica", 12, "bold")).pack(anchor="w")
        stats_frame = ttk.Frame(right)
        stats_frame.pack(anchor="w", pady=(6,8))
        self.lbl_media = ttk.Label(stats_frame, text="Media: -")
        self.lbl_media.pack(anchor="w")
        self.lbl_var = ttk.Label(stats_frame, text="Varianza (muestral o poblacional según contexto): -")
        self.lbl_var.pack(anchor="w")
        self.lbl_minmax = ttk.Label(stats_frame, text="Min / Max: -")
        self.lbl_minmax.pack(anchor="w")
        self.lbl_counts = ttk.Label(stats_frame, text="Conteos (discreta): -")
        self.lbl_counts.pack(anchor="w")

        #Área de figura matplotlib
        self.fig = Figure(figsize=(5.5, 4), dpi=86)
        self.ax = self.fig.add_subplot(111)
        self.canvas = FigureCanvasTkAgg(self.fig, master=right)
        self.canvas_widget = self.canvas.get_tk_widget()
        self.canvas_widget.pack(pady=(8,0))

        #botón para cambiar tipo de gráfico
        graph_frame = ttk.Frame(right)
        graph_frame.pack(pady=(6,0))
        ttk.Button(graph_frame, text="Histograma (continua)", command=lambda: self.plotear(tipo="hist")).grid(row=0, column=0, padx=4)
        ttk.Button(graph_frame, text="Barras (discreta)", command=lambda: self.plotear(tipo="bar")).grid(row=0, column=1, padx=4)

        #estado de parámetros dinámicos
        self.param_entries = {}

        #Menú de ayuda (opcional)
        menubar = tk.Menu(self)
        helpmenu = tk.Menu(menubar, tearoff=0)
        helpmenu.add_command(label="Instrucciones", command=self.mostrar_instrucciones)
        menubar.add_cascade(label="Ayuda", menu=helpmenu)
        self.config(menu=menubar)

    # ------------------ Métodos GUI ------------------

    def mostrar_instrucciones(self):
        txt = (
            "1) Carga un archivo CSV/TXT con una columna de números ri en (0,1) o genera ri aleatorios.\n"
            "2) Selecciona la distribución y completa sus parámetros.\n"
            "3) Indica cuántas muestras generar y pulsa 'Generar variables'.\n"
            "4) Visualiza estadísticas y elige 'Histograma' o 'Barras'.\n"
            "5) Exporta los resultados a CSV si lo deseas."
        )
        messagebox.showinfo("Instrucciones", txt)

    def cargar_ri(self):
        path = filedialog.askopenfilename(title="Seleccionar CSV/TXT", filetypes=[("CSV files","*.csv"),("Text files","*.txt"),("All files","*.*")])
        if not path:
            return
        try:
            arr = cargar_ri_desde_csv(path)
            if not arr:
                messagebox.showwarning("Archivo vacío", "No se encontraron números válidos en el archivo.")
                return
            #validar que estén en (0,1)
            arr_valid = []
            for v in arr:
                try:
                    fv = float(v)
                    if fv <= 0.0:
                        fv = EPS
                    if fv >= 1.0:
                        fv = 1.0 - EPS
                    arr_valid.append(fv)
                except:
                    continue
            self.r_list = arr_valid
            self.lbl_ri_info.config(text=f"ri cargados: {len(self.r_list)} (desde archivo)")
            messagebox.showinfo("Carga exitosa", f"Se cargaron {len(self.r_list)} números ri (primeros 5 mostrados).")
        except Exception as ex:
            messagebox.showerror("Error al cargar", str(ex))

    def generar_ri_random(self):
        #abre un pequeño diálogo para pedir cuántos
        n = self.prompt_num("¿Cuántos ri deseas generar?", default="100")
        if n is None:
            return
        n = int(n)
        self.r_list = [random.random() for _ in range(n)]
        self.lbl_ri_info.config(text=f"ri generados: {len(self.r_list)} (aleatorio)")
        messagebox.showinfo("Generados", f"Se generaron {n} números ri aleatorios.")

    def prompt_num(self, prompt_text, default="100"):
        #ventana modal simple para pedir número
        dlg = tk.Toplevel(self)
        dlg.transient(self)
        dlg.title("Valor")
        ttk.Label(dlg, text=prompt_text).pack(padx=8, pady=6)
        ent = ttk.Entry(dlg)
        ent.insert(0, default)
        ent.pack(padx=8, pady=(0,8))
        val = {"result": None}
        def ok():
            try:
                v = int(ent.get())
                if v <= 0:
                    raise ValueError
                val["result"] = v
                dlg.destroy()
            except:
                messagebox.showwarning("Valor inválido", "Introduce un entero positivo.")
        def cancel():
            dlg.destroy()
        btnf = ttk.Frame(dlg)
        btnf.pack(pady=(0,8))
        ttk.Button(btnf, text="OK", command=ok).grid(row=0, column=0, padx=6)
        ttk.Button(btnf, text="Cancelar", command=cancel).grid(row=0, column=1, padx=6)
        self.wait_window(dlg)
        return val["result"]

    def actualizar_parametros(self, event=None):
        #limpiar frame
        for w in self.param_frame.winfo_children():
            w.destroy()
        self.param_entries.clear()
        d = self.dist_var.get()
        if d == "Bernoulli":
            ttk.Label(self.param_frame, text="p (0..1)").pack(anchor="w")
            e = ttk.Entry(self.param_frame, width=12); e.pack(anchor="w")
            e.insert(0, "0.5")
            self.param_entries['p'] = e
        elif d == "Uniforme":
            ttk.Label(self.param_frame, text="a (real)").pack(anchor="w")
            a = ttk.Entry(self.param_frame, width=12); a.pack(anchor="w"); a.insert(0, "0")
            ttk.Label(self.param_frame, text="b (real, > a)").pack(anchor="w")
            b = ttk.Entry(self.param_frame, width=12); b.pack(anchor="w"); b.insert(0, "1")
            self.param_entries['a'] = a; self.param_entries['b'] = b
        elif d == "Exponencial":
            ttk.Label(self.param_frame, text="λ (lambda) > 0 (tasa)").pack(anchor="w")
            e = ttk.Entry(self.param_frame, width=12); e.pack(anchor="w"); e.insert(0, "1")
            self.param_entries['lambda'] = e
        elif d == "Poisson":
            ttk.Label(self.param_frame, text="λ (lambda) > 0 (media)").pack(anchor="w")
            e = ttk.Entry(self.param_frame, width=12); e.pack(anchor="w"); e.insert(0, "3")
            self.param_entries['lambda'] = e
        elif d == "Binomial":
            ttk.Label(self.param_frame, text="n (entero >=0)").pack(anchor="w")
            n = ttk.Entry(self.param_frame, width=12); n.pack(anchor="w"); n.insert(0, "10")
            ttk.Label(self.param_frame, text="p (0..1)").pack(anchor="w")
            p = ttk.Entry(self.param_frame, width=12); p.pack(anchor="w"); p.insert(0, "0.5")
            self.param_entries['n'] = n; self.param_entries['p'] = p
        elif d == "Normal":
            ttk.Label(self.param_frame, text="μ (media)").pack(anchor="w")
            mu = ttk.Entry(self.param_frame, width=12); mu.pack(anchor="w"); mu.insert(0, "0")
            ttk.Label(self.param_frame, text="σ (desviación estándar) > 0").pack(anchor="w")
            sigma = ttk.Entry(self.param_frame, width=12); sigma.pack(anchor="w"); sigma.insert(0, "1")
            self.param_entries['mu'] = mu; self.param_entries['sigma'] = sigma
        else:
            #nada seleccionado
            pass

    def validar_parametros(self):
        d = self.dist_var.get()
        if not d:
            messagebox.showwarning("Atención", "Selecciona una distribución.")
            return None
        params = {}
        try:
            if d == "Bernoulli":
                p = float(self.param_entries['p'].get())
                if not (0 <= p <= 1):
                    raise ValueError("p debe estar en [0,1]")
                params['p'] = p
            elif d == "Uniforme":
                a = float(self.param_entries['a'].get())
                b = float(self.param_entries['b'].get())
                if not (a < b):
                    raise ValueError("Debe cumplirse a < b")
                params['a'] = a; params['b'] = b
            elif d == "Exponencial":
                lam = float(self.param_entries['lambda'].get())
                if lam <= 0:
                    raise ValueError("λ debe ser > 0")
                params['lambda'] = lam
            elif d == "Poisson":
                lam = float(self.param_entries['lambda'].get())
                if lam <= 0:
                    raise ValueError("λ debe ser > 0")
                params['lambda'] = lam
            elif d == "Binomial":
                n = int(self.param_entries['n'].get())
                p = float(self.param_entries['p'].get())
                if n < 0 or not (0 <= p <= 1):
                    raise ValueError("n >= 0 y p en [0,1]")
                params['n'] = n; params['p'] = p
            elif d == "Normal":
                mu = float(self.param_entries['mu'].get())
                sigma = float(self.param_entries['sigma'].get())
                if sigma <= 0:
                    raise ValueError("σ debe ser > 0")
                params['mu'] = mu; params['sigma'] = sigma
            else:
                raise ValueError("Distribución no soportada")
        except Exception as ex:
            messagebox.showerror("Parámetros inválidos", str(ex))
            return None
        return params

    def generar_variables(self):
        params = self.validar_parametros()
        if params is None:
            return
        try:
            N = int(self.entry_n.get())
            if N <= 0:
                raise ValueError
        except:
            messagebox.showwarning("Atención", "Número de muestras inválido. Introduce un entero positivo.")
            return
        #si no hay r_list cargados, preguntar si usar generador interno
        if not self.r_list:
            if GUI_MAIN_AVAILABLE:
                #ofrecimiento: si gui_main ofrece generadores, preguntar si los usamos
                use_gui_main = messagebox.askyesno("ri no cargados", "No hay ri cargados. ¿Deseas generar ri usando el generador del archivo gui_main.py (si existe)?\n(Si no, se generarán ri aleatorios con random.random())")
                if use_gui_main:
                    #intentar usar un generador simple: congruencial lineal si existe
                    try:
                        #usar congruencial lineal con parámetros por defecto si existen
                        if hasattr(gui_main, "congruencial_lineal"):
                            #pedimos parámetros simples
                            x0 = 1
                            a = 1103515245
                            c = 12345
                            m = 2 ** 31
                            self.r_list = gui_main.congruencial_lineal(x0, a, c, m, max(N, 100))
                        else:
                            raise Exception("No se encontró función congruencial_lineal")
                        self.lbl_ri_info.config(text=f"ri generados: {len(self.r_list)} (desde gui_main)")
                    except Exception:
                        #fallback a random
                        self.r_list = [random.random() for _ in range(max(N, 100))]
                        self.lbl_ri_info.config(text=f"ri generados: {len(self.r_list)} (aleatorio)")
                else:
                    self.r_list = [random.random() for _ in range(max(N, 100))]
                    self.lbl_ri_info.config(text=f"ri generados: {len(self.r_list)} (aleatorio)")
            else:
                #no existe gui_main -> generar por random
                self.r_list = [random.random() for _ in range(max(N, 100))]
                self.lbl_ri_info.config(text=f"ri generados: {len(self.r_list)} (aleatorio)")

        #ahora generamos por transformada inversa
        dist = self.dist_var.get()
        ris_used, xs = generar_por_transformada(dist, params, self.r_list, N)
        self.ultimo_r_usado = ris_used
        self.ultimo_x = xs

        #mostrar primeros resultados en el cuadro de texto
        self.txt_result.delete("1.0", tk.END)
        mostrar = min(200, len(xs))
        for i in range(mostrar):
            self.txt_result.insert(tk.END, f"{i+1:>4d} | ri = {ris_used[i]:.12f} | X = {xs[i]}\n")

        #calcular estadísticas (media, varianza, min, max)
        try:
            mu_emp = mean(xs)
        except Exception:
            mu_emp = float('nan')
        try:
            #si la variable es discreta y pequeña, variance funciona; si hay problema atrapamos
            var_emp = variance(xs) if len(xs) > 1 else 0.0
        except Exception:
            var_emp = float('nan')
        mn = min(xs) if xs else None
        mx = max(xs) if xs else None

        self.lbl_media.config(text=f"Media empírica: {mu_emp:.6f}")
        self.lbl_var.config(text=f"Varianza muestral: {var_emp:.6f}")
        self.lbl_minmax.config(text=f"Min / Max: {mn} / {mx}")

        #conteos para discreta
        if dist in ("Bernoulli", "Poisson", "Binomial"):
            c = Counter(xs)
            self.lbl_counts.config(text=f"Conteos: {dict(sorted(c.items()))}")
        else:
            self.lbl_counts.config(text="Conteos: - (distribución continua)")

        #limpiar gráfico y dibujar histograma por defecto si continua
        self.ax.clear()
        if dist in ("Bernoulli", "Poisson", "Binomial"):
            #barras
            vals = sorted(list(set(xs)))
            counts = [xs.count(v) for v in vals]
            self.ax.bar([str(v) for v in vals], counts)
            self.ax.set_title(f"Barras - {dist}")
            self.ax.set_ylabel("Frecuencia")
        else:
            self.ax.hist(xs, bins='auto')
            self.ax.set_title(f"Histograma - {dist}")
            self.ax.set_xlabel("X")
            self.ax.set_ylabel("Frecuencia")
        self.canvas.draw()

        messagebox.showinfo("Listo", f"Generadas {len(xs)} muestras para {dist}.")

    def plotear(self, tipo="hist"):
        if not self.ultimo_x:
            messagebox.showwarning("Sin datos", "Genera primero las variables para poder graficar.")
            return
        self.ax.clear()
        dist = self.dist_var.get()
        xs = self.ultimo_x
        if tipo == "hist":
            if dist in ("Bernoulli", "Poisson", "Binomial"):
                messagebox.showinfo("Tipo gráfico", "La distribución seleccionada es discreta. Usa 'Barras' para ver frecuencias.")
                #igualmente hacer histograma
            self.ax.hist(xs, bins='auto')
            self.ax.set_title(f"Histograma - {dist}")
            self.ax.set_xlabel("X")
            self.ax.set_ylabel("Frecuencia")
        else:
            #barras (discreta)
            c = Counter(xs)
            vals = list(sorted(c.keys()))
            freqs = [c[v] for v in vals]
            self.ax.bar([str(v) for v in vals], freqs)
            self.ax.set_title(f"Barras - {dist}")
            self.ax.set_ylabel("Frecuencia")
        self.canvas.draw()

    def exportar_csv(self):
        if not self.ultimo_x:
            messagebox.showwarning("Sin resultados", "No hay resultados para exportar. Genera primero las variables.")
            return
        path = filedialog.asksaveasfilename(defaultextension=".csv", filetypes=[("CSV file","*.csv")])
        if not path:
            return
        dist = self.dist_var.get()
        params = {}
        for k, e in self.param_entries.items():
            try:
                params[k] = e.get()
            except:
                params[k] = str(e)
        try:
            guardar_resultados_csv(path, self.ultimo_r_usado, self.ultimo_x, dist, params)
            messagebox.showinfo("Exportado", f"Resultados exportados a:\n{path}")
        except Exception as ex:
            messagebox.showerror("Error exportando", str(ex))

    def limpiar_resultados(self):
        self.txt_result.delete("1.0", tk.END)
        self.lbl_media.config(text="Media empírica: -")
        self.lbl_var.config(text="Varianza muestral: -")
        self.lbl_minmax.config(text="Min / Max: -")
        self.lbl_counts.config(text="Conteos: -")
        self.ax.clear()
        self.canvas.draw()
        self.ultimo_x = []
        self.ultimo_r_usado = []

# ---------------------------
# Punto de entrada (Main)
# ---------------------------

def main():
    app = SimuladorApp()
    app.mainloop()

if __name__ == "__main__":
    main()
