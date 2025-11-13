
#Generador de números pseudoaleatorios GUI + Pruebas estadísticas
#By Edwin Barragán Barrios -- 22/09/2025

import tkinter as tk
from tkinter import ttk, messagebox
from math import ceil, sqrt
import math

#Se importa scipy para funciones estadísticas.
try:
    from scipy import stats
    SCIPY_AVAILABLE = True
except Exception:
    SCIPY_AVAILABLE = False

#======= Solo funciones de generación =======
def central_digits(num_str, keep):
    if len(num_str) < 2 * keep:
        num_str = num_str.zfill(2 * keep)
    start = (len(num_str) - keep) // 2
    return num_str[start:start + keep]

def cuadrados_medios(e, n, x0):
    xi = int(str(x0).zfill(e)[-e:])
    res = []
    for _ in range(n):
        yi = xi ** 2
        yi_str = str(yi).zfill(2 * e)
        start = (len(yi_str) - e) // 2
        xi = int(yi_str[start:start + e])
        ri = xi / (10**e - 1) if (10**e - 1) != 0 else 0.0
        res.append(ri)
    return res

def productos_medios(D, n, x0, x1):
    if D % 2 != 0: D += 1
    xi, xj = int(str(x0).zfill(D)[-D:]), int(str(x1).zfill(D)[-D:])
    denom = 10**D - 1
    res = []
    for _ in range(n):
        yi = xi * xj
        new = int(central_digits(str(yi), D))
        ri = new / denom if denom != 0 else 0.0
        res.append(ri)
        xi, xj = xj, new
    return res

def congruencial_lineal(X0, a, c, m, n):
    xi = X0 % m
    res = []
    for _ in range(n):
        xi = (a * xi + c) % m
        ri = xi / (m - 1) if (m - 1) != 0 else 0.0
        res.append(ri)
    return res

def congruencial_multiplicativo(X0, k, g, op, n):
    a = (5 + 8 * k) if op == 1 else (3 + 8 * k)
    m = 2 ** g
    xi = X0 % m
    res = []
    for _ in range(n):
        xi = (a * xi) % m
        ri = xi / (m - 1) if (m - 1) != 0 else 0.0
        res.append(ri)
    return res

def congruencial_aditivo(semillas, m, n):
    k = len(semillas)
    seq = semillas[:]
    res = []
    for i in range(k, k + n):
        xi = (seq[i - 1] + seq[i - k]) % m
        seq.append(xi)
        ri = xi / (m - 1) if (m - 1) != 0 else 0.0
        res.append(ri)
    return res

def multiplicador_constante(D, x0, a, n):
    denom = 10**D - 1
    xi = int(str(x0).zfill(D)[-D:])
    a = int(str(a).zfill(D)[-D:])
    res = []
    for _ in range(n):
        yi = a * xi
        xi = int(central_digits(str(yi), D))
        ri = xi / denom if denom != 0 else 0.0
        res.append(ri)
    return res

#======= Funciones de las pruebas estadísticas =======
def prueba_medias(ri_list, conf_level):
    """Prueba de medias: H0: media = 0.5. Devuelve (media, li, ls, pasa_bool, z_crit)."""
    n = len(ri_list)
    if n == 0:
        raise ValueError("Lista vacía")
    media = sum(ri_list) / n
    alpha = 1 - conf_level
    #Se usa scipy si está disponible para obtener z crítico; si no, se usa aproximación inversa normal
    if SCIPY_AVAILABLE:
        z = stats.norm.ppf(1 - alpha/2)
    else:
        z = _inv_norm_approx(1 - alpha/2)
    sigma = math.sqrt(1.0 / (12.0 * n))
    li = 0.5 - z * sigma
    ls = 0.5 + z * sigma
    pasa = (li <= media <= ls)
    return media, li, ls, pasa, z

def prueba_chi2(ri_list, conf_level):
    """Prueba Chi-cuadrada para uniformidad en (0,1).
       Se divide en k = ceil(sqrt(n)) intervalos.
       Devuelve (chi2_stat, chi2_crit, pasa_bool, k, O_list, E)."""
    n = len(ri_list)
    if n == 0:
        raise ValueError("Lista vacía")
    k = int(ceil(sqrt(n))) or 1
    #construir conteo en k intervalos
    O = [0] * k
    for x in ri_list:
        idx = min(int(x * k), k - 1)
        O[idx] += 1
    E = n / k
    chi2 = sum((o - E) ** 2 / E for o in O)
    df = k - 1
    alpha = 1 - conf_level
    if SCIPY_AVAILABLE:
        crit = stats.chi2.ppf(1 - alpha, df=df)
    else:
        raise RuntimeError("Chi-cuadrada requiere scipy. Instala scipy con: pip install scipy")
    pasa = (chi2 < crit)
    return chi2, crit, pasa, k, O, E, df

def prueba_ks(ri_list, conf_level):
    """Prueba K-S (one-sample) para uniformidad.
       Devuelve (D_stat, D_crit, pasa_bool, Dplus, Dminus)."""
    n = len(ri_list)
    if n == 0:
        raise ValueError("Lista vacía")
    r_sorted = sorted(ri_list)
    D_plus = max(((i + 1) / n) - r_sorted[i] for i in range(n))
    D_minus = max(r_sorted[i] - (i / n) for i in range(n))
    D = max(D_plus, D_minus)
    alpha = 1 - conf_level
    if SCIPY_AVAILABLE:
        #Distribución finita de K-S
        try:
            crit = stats.kstwo.ppf(1 - alpha, n)
        except Exception:
            # Fallback to asymptotic if kstwo not available
            crit = stats.kstwobign.ppf(1 - alpha) / math.sqrt(n)
    else:
        raise RuntimeError("K-S requiere scipy. Instala scipy con: pip install scipy")
    pasa = (D < crit)
    return D, crit, pasa, D_plus, D_minus

#Aproximación inversa de la normal (Acklam) para cuando scipy no esté disponible (usada solo para z)
def _inv_norm_approx(p):
    #==== Tablas de aporximación ====
    #Acklam's approximation constants
    #source: Peter John Acklam (public domain)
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

#======= Interfaz gráfica (GUI) del programa =======
class App(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("Simulador de Números Pseudoaleatorios (con pruebas)")
        self.geometry("900x520")  #ancho mayor para que entren las pruebas a la derecha
        self.resizable(True, True)

        #Container principal: izquierda (generador) y derecha (pruebas)
        main = ttk.Frame(self)
        main.pack(fill="both", expand=True, padx=8, pady=8)

        left = ttk.Frame(main)
        left.grid(row=0, column=0, sticky="nw", padx=(0,20))

        right = ttk.Frame(main)
        right.grid(row=0, column=1, sticky="ne")

        #--- Sección izquierda: generación ---
        ttk.Label(left, text="Simulador de Números Pseudoaleatorios", font=("Helvetica", 14, "bold"), foreground="DarkBlue").pack(pady=4)

        ttk.Label(left, text="Seleccionar método:").pack(pady=(6,0))
        self.metodo = tk.StringVar()
        metodos = [
            "1 - Cuadrados Medios",
            "2 - Productos Medios",
            "3 - Congruencial Lineal",
            "4 - Congruencial Multiplicativo",
            "5 - Congruencial Aditivo",
            "6 - Multiplicador Constante"
        ]
        combo = ttk.Combobox(left, values=metodos, textvariable=self.metodo, state="readonly", width=30)
        combo.pack()
        combo.bind("<<ComboboxSelected>>", self.update_fields)

        #Frame dinámico para parámetros
        self.param_frame = ttk.Frame(left, relief="flat")
        self.param_frame.pack(pady=6, fill="x")

        #Área de resultados
        ttk.Label(left, text="Números pseudoaleatorios generados (ri):").pack(pady=(6,0))
        self.result_text = tk.Text(left, width=55, height=16)
        self.result_text.pack(pady=4)

        ttk.Button(left, text="Generar", command=self.generar).pack(pady=(2,8))

        #--- Sección derecha: pruebas estadísticas ---
        ttk.Label(right, text="Pruebas estadísticas", font=("Helvetica", 12, "bold"), foreground="DarkOrange").pack(pady=6)
        #Nivel de confianza
        cf_frame = ttk.Frame(right)
        cf_frame.pack(pady=(0,6))
        ttk.Label(cf_frame, text="Nivel de confianza (%)").grid(row=0, column=0, padx=4)
        self.conf_entry = ttk.Entry(cf_frame, width=8)
        self.conf_entry.grid(row=0, column=1)
        self.conf_entry.insert(0, "95")

        #Botones y áreas de resultado
        #Prueba de medias
        med_frame = ttk.LabelFrame(right, text="Prueba de Medias (aleatoriedad)")
        med_frame.pack(fill="x", pady=6)
        ttk.Button(med_frame, text="Generar Prueba de Medias", command=self.run_prueba_medias).pack(pady=6)
        self.med_result = ttk.Label(med_frame, text="Resultado: -")
        self.med_result.pack(padx=6, pady=(0,6))

        #Chi-cuadrada
        chi_frame = ttk.LabelFrame(right, text="Prueba Chi-cuadrada (uniformidad)")
        chi_frame.pack(fill="x", pady=6)
        ttk.Button(chi_frame, text="Generar Prueba Chi-cuadrada", command=self.run_prueba_chi).pack(pady=6)
        self.chi_result = ttk.Label(chi_frame, text="Resultado: -")
        self.chi_result.pack(padx=6, pady=(0,6))

        #Kolmogorov-Smirnov
        ks_frame = ttk.LabelFrame(right, text="Prueba Kolmogorov-Smirnov (uniformidad)")
        ks_frame.pack(fill="x", pady=6)
        ttk.Button(ks_frame, text="Generar Prueba K-S", command=self.run_prueba_ks).pack(pady=6)
        self.ks_result = ttk.Label(ks_frame, text="Resultado: -")
        self.ks_result.pack(padx=6, pady=(0,6))

        #=== scipy ===
        if not SCIPY_AVAILABLE:
            ttk.Label(right, text="(Requiere scipy para valores críticos K-S y Chi2)\nInstalar: pip install scipy", foreground="red", wraplength=220).pack(pady=6)

        #Variables de sesión
        self.entries = {}
        self.last_numbers = []  #guardar el último conjunto de ri generados

    #--- Helpers de interfaz ---
    def clear_params(self):
        for w in self.param_frame.winfo_children():
            w.destroy()

    def add_entry(self, label):
        ttk.Label(self.param_frame, text=label).pack(anchor="w")
        e = ttk.Entry(self.param_frame, width=30)
        e.pack(anchor="w", pady=(0,4))
        return e

    def update_fields(self, _=None):
        self.clear_params()
        m = self.metodo.get()[0] if self.metodo.get() else None
        self.entries = {}

        if m == "1":  #cuadrados medios
            self.entries["e"] = self.add_entry("Número de dígitos e")
            self.entries["n"] = self.add_entry("Cantidad n")
            self.entries["x0"] = self.add_entry("Semilla X0")
        elif m == "2":
            self.entries["D"] = self.add_entry("Número de dígitos D")
            self.entries["x0"] = self.add_entry("Semilla X0")
            self.entries["x1"] = self.add_entry("Semilla X1")
            self.entries["n"] = self.add_entry("Cantidad n")
        elif m == "3":
            for lab in ["X0", "a", "c", "m", "n"]:
                self.entries[lab] = self.add_entry(lab)
        elif m == "4":
            for lab in ["X0", "k", "g", "opción (1 o 2)", "n"]:
                self.entries[lab] = self.add_entry(lab)
        elif m == "5":
            self.entries["semillas"] = self.add_entry("Semillas (separadas por espacio)")
            self.entries["m"] = self.add_entry("Módulo m")
            self.entries["n"] = self.add_entry("Cantidad n")
        elif m == "6":
            for lab in ["D", "X0", "a", "n"]:
                self.entries[lab] = self.add_entry(lab)

    #--- Generación de números ---
    def generar(self):
        self.result_text.delete("1.0", tk.END)
        m = self.metodo.get()
        if not m:
            messagebox.showwarning("Atención", "Seleccione un método")
            return
        try:
            key = m[0]
            e = self.entries
            if key == "1":
                res = cuadrados_medios(int(e["e"].get()), int(e["n"].get()), int(e["x0"].get()))
            elif key == "2":
                res = productos_medios(int(e["D"].get()), int(e["n"].get()), int(e["x0"].get()), int(e["x1"].get()))
            elif key == "3":
                res = congruencial_lineal(int(e["X0"].get()), int(e["a"].get()), int(e["c"].get()), int(e["m"].get()), int(e["n"].get()))
            elif key == "4":
                res = congruencial_multiplicativo(int(e["X0"].get()), int(e["k"].get()), int(e["g"].get()),
                                                 int(e["opción (1 o 2)"].get()), int(e["n"].get()))
            elif key == "5":
                semillas = list(map(int, e["semillas"].get().split()))
                res = congruencial_aditivo(semillas, int(e["m"].get()), int(e["n"].get()))
            else:
                res = multiplicador_constante(int(e["D"].get()), int(e["X0"].get()), int(e["a"].get()), int(e["n"].get()))
            #Guarda los últimos números y los muestra
            self.last_numbers = res[:]
            #Mostrar con 10 decimales
            self.result_text.insert(tk.END, "\n".join(f"{r:.10f}" for r in res))
            #Reset resultados de pruebas
            self.med_result.config(text="Resultado: -")
            self.chi_result.config(text="Resultado: -")
            self.ks_result.config(text="Resultado: -")
        except Exception as ex:
            messagebox.showerror("Error", f"Ocurrió un error: {ex}")

    #--- Ejecución de pruebas ---
    def _leer_conf(self):
        raw = self.conf_entry.get().strip()
        if not raw:
            return 0.95
        try:
            v = float(raw) / 100.0
            if not (0 < v < 1):
                raise ValueError
            return v
        except Exception:
            messagebox.showwarning("Atención", "Nivel de confianza inválido. Usando 95%.")
            return 0.95

    def run_prueba_medias(self):
        if not self.last_numbers:
            messagebox.showwarning("Atención", "Genera primero los números (ri) antes de ejecutar la prueba.")
            return
        conf = self._leer_conf()
        try:
            media, li, ls, pasa, zcrit = prueba_medias(self.last_numbers, conf)
            texto = f"Media = {media:.6f} | LI = {li:.6f} | LS = {ls:.6f} | Zcrit={zcrit:.4f}"
            self.med_result.config(text=f"Resultado: {texto}")
            if pasa:
                messagebox.showinfo("Prueba de Medias", f"✅ Cumple la prueba de medias (nivel {conf*100:.1f}%).\n{texto}")
            else:
                messagebox.showwarning("Prueba de Medias", f"❌ NO cumple la prueba de medias (nivel {conf*100:.1f}%).\n{texto}")
        except Exception as ex:
            messagebox.showerror("Error en Prueba de Medias", str(ex))

    def run_prueba_chi(self):
        if not self.last_numbers:
            messagebox.showwarning("Atención", "Genera primero los números (ri) antes de ejecutar la prueba.")
            return
        if not SCIPY_AVAILABLE:
            messagebox.showerror("Falta scipy", "La prueba Chi-cuadrada requiere scipy. Instala con: pip install scipy")
            return
        conf = self._leer_conf()
        try:
            chi2_stat, chi2_crit, pasa, k, O, E, df = prueba_chi2(self.last_numbers, conf)
            texto = f"χ² = {chi2_stat:.4f} | crítico (df={df}) = {chi2_crit:.4f} | k={k} | E={E:.3f}"
            self.chi_result.config(text=f"Resultado: {texto}")
            if pasa:
                messagebox.showinfo("Prueba Chi-cuadrada", f"✅ Cumple la prueba Chi-cuadrada (nivel {conf*100:.1f}%).\n{texto}")
            else:
                messagebox.showwarning("Prueba Chi-cuadrada", f"❌ NO cumple la prueba Chi-cuadrada (nivel {conf*100:.1f}%).\n{texto}")
        except Exception as ex:
            messagebox.showerror("Error en Chi-cuadrada", str(ex))

    def run_prueba_ks(self):
        if not self.last_numbers:
            messagebox.showwarning("Atención", "Genera primero los números (ri) antes de ejecutar la prueba.")
            return
        if not SCIPY_AVAILABLE:
            messagebox.showerror("Falta scipy", "La prueba K-S requiere scipy. Instala con: pip install scipy")
            return
        conf = self._leer_conf()
        try:
            D_stat, D_crit, pasa, Dp, Dm = prueba_ks(self.last_numbers, conf)
            texto = f"D = {D_stat:.4f} | crítico = {D_crit:.4f} | D+={Dp:.4f} D-={Dm:.4f}"
            self.ks_result.config(text=f"Resultado: {texto}")
            if pasa:
                messagebox.showinfo("Prueba K-S", f"✅ Cumple la prueba K-S (nivel {conf*100:.1f}%).\n{texto}")
            else:
                messagebox.showwarning("Prueba K-S", f"❌ NO cumple la prueba K-S (nivel {conf*100:.1f}%).\n{texto}")
        except Exception as ex:
            messagebox.showerror("Error en K-S", str(ex))

#==== Método main(principal) del programa ====
if __name__ == "__main__":
    App().mainloop()
