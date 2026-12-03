import json
import heapq
import time
from collections import deque
from typing import Dict, List, Tuple, Optional, Any


class OrquestadorBusqueda:
    def __init__(self, ruta_json: str):
        with open(ruta_json, 'r', encoding='utf-8') as f:
            datos = json.load(f)
        
        self.inicio: str = datos["inicio"]
        self.objetivo: str = datos["objetivo"]
        self.grafo: Dict[str, List[Dict[str, Any]]] = datos["grafo"]
        self.heuristica: Dict[str, float] = datos.get("heuristica", {})

    def _reconstruir_ruta(self, padres: Dict[str, Optional[str]], actual: str) -> List[str]:
        ruta = []
        while actual is not None:
            ruta.append(actual)
            actual = padres.get(actual)
        return ruta[::-1]

    def _calcular_costo_ruta(self, ruta: List[str]) -> float:
        costo_total = 0.0
        for i in range(len(ruta) - 1):
            u, v = ruta[i], ruta[i + 1]
            for arista in self.grafo.get(u, []):
                if arista["destino"] == v:
                    costo_total += arista["costo"]
                    break
        return costo_total

    # 1. Breadth-First Search (BFS) - Búsqueda en Anchura
    def bfs(self) -> Tuple[bool, List[str], float, int]:
        cola = deque([self.inicio])
        visitados = {self.inicio}
        padres = {self.inicio: None}
        nodos_expandidos = 0

        while cola:
            actual = cola.popleft()
            nodos_expandidos += 1

            if actual == self.objetivo:
                ruta = self._reconstruir_ruta(padres, actual)
                return True, ruta, self._calcular_costo_ruta(ruta), nodos_expandidos

            for vecino in self.grafo.get(actual, []):
                destino = vecino["destino"]
                if destino not in visitados:
                    visitados.add(destino)
                    padres[destino] = actual
                    cola.append(destino)

        return False, [], 0.0, nodos_expandidos

    # 2. Depth-First Search (DFS) - Búsqueda en Profundidad
    def dfs(self) -> Tuple[bool, List[str], float, int]:
        pila = [self.inicio]
        visitados = set()
        padres = {self.inicio: None}
        nodos_expandidos = 0

        while pila:
            actual = pila.pop()
            if actual in visitados:
                continue
            
            visitados.add(actual)
            nodos_expandidos += 1

            if actual == self.objetivo:
                ruta = self._reconstruir_ruta(padres, actual)
                return True, ruta, self._calcular_costo_ruta(ruta), nodos_expandidos

            # Se invierte para mantener el orden natural de exploración
            for vecino in reversed(self.grafo.get(actual, [])):
                destino = vecino["destino"]
                if destino not in visitados:
                    padres[destino] = actual
                    pila.append(destino)

        return False, [], 0.0, nodos_expandidos

    # 3. Uniform Cost Search (UCS) - Búsqueda de Costo Uniforme
    def ucs(self) -> Tuple[bool, List[str], float, int]:
        # Cola de prioridad: (costo_acumulado, nodo_actual)
        cola_prioridad = [(0.0, self.inicio)]
        mejores_costos = {self.inicio: 0.0}
        padres = {self.inicio: None}
        nodos_expandidos = 0

        while cola_prioridad:
            costo_actual, actual = heapq.heappop(cola_prioridad)
            
            if costo_actual > mejores_costos.get(actual, float('inf')):
                continue

            nodos_expandidos += 1

            if actual == self.objetivo:
                ruta = self._reconstruir_ruta(padres, actual)
                return True, ruta, costo_actual, nodos_expandidos

            for vecino in self.grafo.get(actual, []):
                destino = vecino["destino"]
                nuevo_costo = costo_actual + vecino["costo"]
                if nuevo_costo < mejores_costos.get(destino, float('inf')):
                    mejores_costos[destino] = nuevo_costo
                    padres[destino] = actual
                    heapq.heappush(cola_prioridad, (nuevo_costo, destino))

        return False, [], 0.0, nodos_expandidos

    # 4. Greedy Best-First Search - Búsqueda Voraz
    def greedy(self) -> Tuple[bool, List[str], float, int]:
        if not self.heuristica:
            raise ValueError("El JSON no contiene heurísticas para ejecutar Greedy.")

        # Cola de prioridad: (h(n), nodo_actual)
        cola_prioridad = [(self.heuristica.get(self.inicio, float('inf')), self.inicio)]
        visitados = {self.inicio}
        padres = {self.inicio: None}
        nodos_expandidos = 0

        while cola_prioridad:
            _, actual = heapq.heappop(cola_prioridad)
            nodos_expandidos += 1

            if actual == self.objetivo:
                ruta = self._reconstruir_ruta(padres, actual)
                return True, ruta, self._calcular_costo_ruta(ruta), nodos_expandidos

            for vecino in self.grafo.get(actual, []):
                destino = vecino["destino"]
                if destino not in visitados:
                    visitados.add(destino)
                    padres[destino] = actual
                    h = self.heuristica.get(destino, float('inf'))
                    heapq.heappush(cola_prioridad, (h, destino))

        return False, [], 0.0, nodos_expandidos

    # 5. A* Search (A Estrella)
    def a_estrella(self) -> Tuple[bool, List[str], float, int]:
        if not self.heuristica:
            raise ValueError("El JSON no contiene heurísticas para ejecutar A*.")

        # Cola de prioridad: (f(n) = g(n) + h(n), g(n), nodo_actual)
        h_inicio = self.heuristica.get(self.inicio, 0.0)
        cola_prioridad = [(h_inicio, 0.0, self.inicio)]
        mejores_g = {self.inicio: 0.0}
        padres = {self.inicio: None}
        nodos_expandidos = 0

        while cola_prioridad:
            _, g_actual, actual = heapq.heappop(cola_prioridad)

            if g_actual > mejores_g.get(actual, float('inf')):
                continue

            nodos_expandidos += 1

            if actual == self.objetivo:
                ruta = self._reconstruir_ruta(padres, actual)
                return True, ruta, g_actual, nodos_expandidos

            for vecino in self.grafo.get(actual, []):
                destino = vecino["destino"]
                nuevo_g = g_actual + vecino["costo"]
                if nuevo_g < mejores_g.get(destino, float('inf')):
                    mejores_g[destino] = nuevo_g
                    padres[destino] = actual
                    f_nuevo = nuevo_g + self.heuristica.get(destino, float('inf'))
                    heapq.heappush(cola_prioridad, (f_nuevo, nuevo_g, destino))

        return False, [], 0.0, nodos_expandidos

    # 6. Hill Climbing (Ascenso de Colinas - Steepest Ascent sin backtracking)
    def hill_climbing(self) -> Tuple[bool, List[str], float, int]:
        if not self.heuristica:
            raise ValueError("El JSON no contiene heurísticas para ejecutar Hill Climbing.")

        actual = self.inicio
        ruta = [actual]
        visitados = {actual}
        nodos_expandidos = 0

        while actual != self.objetivo:
            nodos_expandidos += 1
            vecinos = self.grafo.get(actual, [])
            
            # Filtrar vecinos no visitados
            candidatos = [v["destino"] for v in vecinos if v["destino"] not in visitados]
            if not candidatos:
                # Callejón sin salida
                return False, ruta, 0.0, nodos_expandidos

            # Elegir el vecino con la menor heurística (más cercano al objetivo)
            mejor_vecino = min(candidatos, key=lambda n: self.heuristica.get(n, float('inf')))
            
            # Si el mejor vecino no mejora o iguala la heurística actual, se estanca en mínimo local
            if self.heuristica.get(mejor_vecino, float('inf')) >= self.heuristica.get(actual, float('inf')):
                return False, ruta, 0.0, nodos_expandidos

            actual = mejor_vecino
            visitados.add(actual)
            ruta.append(actual)

        return True, ruta, self._calcular_costo_ruta(ruta), nodos_expandidos

    def ejecutar_todos(self):
        algoritmos = [
            ("BFS (Anchura)", self.bfs),
            ("DFS (Profundidad)", self.dfs),
            ("UCS (Costo Uniforme)", self.ucs),
            ("Greedy (Voraz)", self.greedy),
            ("A* (A Estrella)", self.a_estrella),
            ("Hill Climbing", self.hill_climbing)
        ]

        print(f"\nEvaluando problema: Inicio [{self.inicio}] -> Objetivo [{self.objetivo}]")
        print("=" * 95)
        print(f"{'ALGORITMO':<22} | {'ESTADO':<12} | {'COSTO':<8} | {'EXPANDIDOS':<10} | {'TIEMPO (ms)':<11} | {'RUTA'}")
        print("-" * 95)

        for nombre, funcion in algoritmos:
            t_inicio = time.perf_counter()
            try:
                exito, ruta, costo, expandidos = funcion()
                t_fin = time.perf_counter()


        print("=" * 95 + "\n")


if __name__ == "__main__":
    orquestador = OrquestadorBusqueda("grafo.json")
    orquestador.ejecutar_todos()                print(f"{nombre:<22} | {estado:<12} | {costo_str:<8} | {expandidos:<10} | {tiempo_ms:<11.4f} | {ruta_str}")
            except ValueError as e:
                print(f"{nombre:<22} | {'OMITIDO':<12} | {'N/A':<8} | {'0':<10} | {'0.0000':<11} | {str(e)}")
                tiempo_ms = (t_fin - t_inicio) * 1000
                costo_str = f"{costo:.2f}" if exito else "N/A"
                ruta_str = " -> ".join(ruta) if exito else f"Atascado en {ruta[-1]}" if ruta else "Sin ruta"

