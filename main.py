import numpy as np
from scipy.spatial import Voronoi, Delaunay, KDTree, ConvexHull
from scipy.spatial.qhull import QhullError
import matplotlib.pyplot as plt
import time
import sys
import tkinter as tk
from tkinter import filedialog, simpledialog, messagebox

def find_largest_empty_sphere(points):
    start_time = time.perf_counter()
    try:
        hull = ConvexHull(points)
    except QhullError:
        print("\nНеможливо побудувати 3D опуклу оболонку!")
        return None, 0.0, 0.0, None

    vor = Voronoi(points)
    tree = KDTree(points)
    del_tri = Delaunay(points)
    print(f"  Діаграма Вороного: {len(vor.vertices)} вершин.")
    print(f"  Опукла оболонка: {len(hull.simplices)} граней.")
    inside_indices = del_tri.find_simplex(vor.vertices) >= 0
    candidates = vor.vertices[inside_indices]
    print(f"  Знайдено {len(candidates)} кандидатів від діаграми Вороного.")
    if len(points) < 100:
        print("  Мало точок. Генеруємо додаткову щільну сітку кандидатів...")
        min_bounds = np.min(points, axis=0)
        max_bounds = np.max(points, axis=0)
        grid_x, grid_y, grid_z = np.mgrid[min_bounds[0]:max_bounds[0]:20j, 
                                          min_bounds[1]:max_bounds[1]:20j, 
                                          min_bounds[2]:max_bounds[2]:20j]
        grid_points = np.vstack([grid_x.ravel(), grid_y.ravel(), grid_z.ravel()]).T
        inside_grid_indices = del_tri.find_simplex(grid_points) >= 0
        grid_candidates = grid_points[inside_grid_indices]
        if len(candidates) > 0:
            candidates = np.vstack((candidates, grid_candidates))
        else:
            candidates = grid_candidates
        print(f"  Після додавання сітки маємо {len(candidates)} кандидатів для перевірки.")
    if len(candidates) == 0:
        print("  Не знайдено жодного кандидата всередині оболонки.")
        return None, 0.0, time.perf_counter() - start_time, hull
    distances_to_points, _ = tree.query(candidates)
    candidates_homo = np.hstack((candidates, np.ones((len(candidates), 1))))
    distances_to_faces_matrix = np.abs(np.dot(candidates_homo, hull.equations.T))
    distances_to_nearest_face = np.min(distances_to_faces_matrix, axis=1)
    valid_radii = np.minimum(distances_to_points, distances_to_nearest_face)
    best_idx = np.argmax(valid_radii)
    best_center = candidates[best_idx]
    max_radius = valid_radii[best_idx]
    exec_time = time.perf_counter() - start_time
    return best_center, max_radius, exec_time, hull

def visualize_result(points, center, radius, hull):
    fig = plt.figure(figsize=(10, 8))
    ax = fig.add_subplot(111, projection='3d')

    point_size = 5 if len(points) < 100 else 1
    point_alpha = 1.0 if len(points) < 100 else 0.1
    ax.scatter(points[:, 0], points[:, 1], points[:, 2], s=point_size, c='blue', alpha=point_alpha, label='Точки множини')
    if hull is not None:
        for i, simplex in enumerate(hull.simplices):
            simplex = np.append(simplex, simplex[0])
            label = 'Межа (Опукла оболонка)' if i == 0 else ""
            ax.plot(points[simplex, 0], points[simplex, 1], points[simplex, 2], 
                    'k-', alpha=0.2, linewidth=1.0, label=label)
    if center is not None and radius > 0:
        u = np.linspace(0, 2 * np.pi, 30)
        v = np.linspace(0, np.pi, 30)
        x_sphere = center[0] + radius * np.outer(np.cos(u), np.sin(v))
        y_sphere = center[1] + radius * np.outer(np.sin(u), np.sin(v))
        z_sphere = center[2] + radius * np.outer(np.ones(np.size(u)), np.cos(v))
        ax.plot_wireframe(x_sphere, y_sphere, z_sphere, color='red', alpha=0.4, label='Справжня порожня куля')
        ax.scatter(*center, color='red', s=50, label='Центр кулі', depthshade=False)
        ax.set_title(f"Найбільша порожня куля (N={len(points)})\nРадіус: {radius:.3f}")
    else:
        ax.set_title(f"Точки (N={len(points)}) - Кулю не знайдено")
    ax.set_xlabel('X')
    ax.set_ylabel('Y')
    ax.set_zlabel('Z')
    handles, labels = ax.get_legend_handles_labels()
    by_label = {l: h for l, h in zip(labels, handles) if l}
    ax.legend(by_label.values(), by_label.keys(), loc='upper right', bbox_to_anchor=(1.1, 1))
    plt.show()

def generate_exceptional_cases(case_type, N):
    """Генерація математичних виняткових випадків з O(n^2) складністю."""
    if case_type == '1':
        n_half = N // 2
        line1 = np.column_stack([np.linspace(0, 100, n_half), np.zeros(n_half), np.zeros(n_half)])
        line2 = np.column_stack([np.full(n_half, 50), np.linspace(0, 100, n_half), np.full(n_half, 50)])
        return np.vstack([line1, line2])
    
    elif case_type == '2': 
        t = np.linspace(0, 10, N)
        return np.column_stack([t, t**2 / 10, t**3 / 100])
    return np.random.rand(N, 3) * 100



class AppGUI:
    def __init__(self, root):
        self.root = root
        self.root.title("Пошук найбільшої порожньої кулі в 3D")
        self.root.geometry("450x300")
        self.root.resizable(False, False)

        lbl_title = tk.Label(root, text="Оберіть спосіб задання точок:", font=("Arial", 12, "bold"))
        lbl_title.pack(pady=15)

        btn_random = tk.Button(root, text="1 - Згенерувати випадково (рівномірно)", width=45, command=self.action_random)
        btn_random.pack(pady=5)

        btn_manual = tk.Button(root, text="2 - Ввести координати вручну", width=45, command=self.action_manual)
        btn_manual.pack(pady=5)

        btn_file = tk.Button(root, text="3 - Зчитати з текстового файлу", width=45, command=self.action_file)
        btn_file.pack(pady=5)

        btn_except = tk.Button(root, text="4 - Виняткові випадки (O(n²) складність)", width=45, command=self.action_exceptional)
        btn_except.pack(pady=5)

    def execute_algorithm(self, points):
        """Спільна функція для запуску обчислень і показу результатів"""
        if points is None or len(points) < 4:
            messagebox.showerror("Помилка", "Недостатньо точок. Для 3D потрібно мінімум 4 точки!")
            return
            
        print("\n" + "="*40)
        print("Починаємо обчислення...")

        center, radius, exec_time, hull = find_largest_empty_sphere(points)
        
        if center is not None:
            msg = (f"РЕЗУЛЬТАТ:\n"
                   f"Центр кулі : ({center[0]:.3f}, {center[1]:.3f}, {center[2]:.3f})\n"
                   f"Радіус кулі: {radius:.3f}\n"
                   f"Час обробки: {exec_time:.4f} сек")
            messagebox.showinfo("Обчислення завершено", msg)
        else:
            messagebox.showwarning("Увага", "Неможливо знайти кулю для даної конфігурації.")
        
        visualize_result(points, center, radius, hull)

    def action_random(self):
        n = simpledialog.askinteger("Ввід", "Скільки випадкових точок згенерувати?", initialvalue=10000, minvalue=4)
        if n:
            points_3d = np.random.rand(n, 3) * 100
            self.execute_algorithm(points_3d)

    def action_manual(self):
        top = tk.Toplevel(self.root)
        top.title("Ручний ввід")
        top.geometry("350x300")
        
        tk.Label(top, text="Введіть координати (X Y Z), кожна точка з нового рядка:").pack(pady=5)
        txt = tk.Text(top, width=40, height=12)
        txt.pack(pady=5)
        
        def on_submit():
            raw_lines = txt.get("1.0", tk.END).strip().split('\n')
            user_points = []
            for i, line in enumerate(raw_lines, 1):
                line = line.strip()
                if not line: continue
                try:
                    coords = [float(c) for c in line.split()]
                    if len(coords) != 3:
                        messagebox.showerror("Помилка", f"Рядок {i}: потрібно рівно 3 числа (X Y Z).")
                        return
                    user_points.append(coords)
                except ValueError:
                    messagebox.showerror("Помилка", f"Рядок {i}: некоректний формат чисел.")
                    return
            top.destroy()
            self.execute_algorithm(np.array(user_points))
            
        tk.Button(top, text="Готово", command=on_submit, width=15).pack(pady=5)

    def action_file(self):
        file_path = filedialog.askopenfilename(title="Оберіть файл з точками", 
                                               filetypes=[("Text Files", "*.txt"), ("All Files", "*.*")])
        if not file_path:
            return
            
        try:
            with open(file_path, 'r', encoding='utf-8') as f:
                lines = f.readlines()
                
            user_points = []
            for line in lines:
                line = line.strip()
                if not line: continue
                try:
                    coords = [float(c) for c in line.split()]
                    if len(coords) == 3:
                        user_points.append(coords)
                except ValueError:
                    pass 
                    
            self.execute_algorithm(np.array(user_points))
        except Exception as e:
            messagebox.showerror("Помилка читання", f"Не вдалося зчитати файл:\n{e}")

    def action_exceptional(self):
        top = tk.Toplevel(self.root)
        top.title("Виняткові випадки")
        top.geometry("300x200")
        
        tk.Label(top, text="Оберіть тип:").pack(pady=5)
        case_var = tk.StringVar(value="1")
        tk.Radiobutton(top, text="Дві мимобіжні прямі", variable=case_var, value="1").pack(anchor=tk.W, padx=40)
        tk.Radiobutton(top, text="Крива моментів", variable=case_var, value="2").pack(anchor=tk.W, padx=40)
        
        tk.Label(top, text="Кількість точок (рекомендовано 1000):").pack(pady=5)
        entry_n = tk.Entry(top, justify='center')
        entry_n.insert(0, "1000")
        entry_n.pack(pady=5)
        
        def on_submit():
            n_str = entry_n.get()
            if not n_str.isdigit() or int(n_str) < 4:
                messagebox.showerror("Помилка", "Введіть коректне число точок.")
                return
                
            n = int(n_str)
            case_type = case_var.get()
            top.destroy()
            
            points_3d = generate_exceptional_cases(case_type, n)
            self.execute_algorithm(points_3d)
            
        tk.Button(top, text="Запустити", command=on_submit, width=15).pack(pady=10)

if __name__ == "__main__":
    root = tk.Tk()
    app = AppGUI(root)
    root.mainloop()