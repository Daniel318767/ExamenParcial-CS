import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

class PerceptronBasico:
    def _init_(self, learning_rate=0.01, n_iters=1000):
        """
        PERCEPTRÓN 1: BÁSICO
        - Una capa
        - Tasa de aprendizaje pequeña (0.01)
        - Épocas fijas (1000)
        - Implementación directa del algoritmo clásico
        """
        self.lr = learning_rate      # Tasa de aprendizaje pequeña
        self.n_iters = n_iters      # Número fijo de épocas
        self.weights = None
        self.bias = None
        self.errors_history = []     # Historial de errores por época
        self.converged_epoch = None # Época de convergencia
    
    def activation_function(self, x):
        """
        Función de activación escalón unitario
        Implementación directa del algoritmo original
        """
        return 1 if x >= 0 else 0
    
    def fit(self, X, y):
        """
        Entrenamiento directo del perceptrón
        Algoritmo clásico de Rosenblatt
        """
        n_samples, n_features = X.shape
        
        # 1. INICIALIZACIÓN: Pesos y bias a cero
        self.weights = np.zeros(n_features)
        self.bias = 0
        self.errors_history = []
        
        print("=== PERCEPTRÓN 1: ENTRENAMIENTO BÁSICO ===")
        print(f"Tasa de aprendizaje: {self.lr}")
        print(f"Épocas máximas: {self.n_iters}")
        print(f"Características: {n_features}")
        print(f"Muestras entrenamiento: {n_samples}")
        
        # 2. ENTRENAMIENTO: Algoritmo directo
        for epoch in range(self.n_iters):
            errors_in_epoch = 0
            
            # Iterar sobre cada muestra de entrenamiento
            for i in range(n_samples):
                # Calcular salida lineal
                linear_output = np.dot(X[i], self.weights) + self.bias
                
                # Aplicar función de activación
                prediction = self.activation_function(linear_output)
                
                # Obtener valor real
                actual = y[i]
                
                # CALCULAR ERROR Y ACTUALIZAR
                error = actual - prediction
                
                if error != 0:
                    # ACTUALIZACIÓN DIRECTA DE PESOS (algoritmo clásico)
                    self.weights += self.lr * error * X[i]
                    self.bias += self.lr * error
                    errors_in_epoch += 1
            
            # Registrar errores de esta época
            self.errors_history.append(errors_in_epoch)
            
            # Mostrar progreso cada 100 épocas
            if epoch % 100 == 0:
                print(f"Época {epoch}: Errores = {errors_in_epoch}")
            
            # Verificar convergencia
            if errors_in_epoch == 0:
                self.converged_epoch = epoch + 1
                print(f"✅ CONVERGENCIA ALCANZADA en época {self.converged_epoch}")
                break
        else:
            print(f"⚠  NO CONVERGIÓ después de {self.n_iters} épocas")
    
    def predict(self, X):
        """
        Predicción directa usando los pesos entrenados
        """
        predictions = []
        
        for i in range(len(X)):
            # Cálculo directo de la salida
            linear_output = np.dot(X[i], self.weights) + self.bias
            prediction = self.activation_function(linear_output)
            predictions.append(prediction)
        
        return np.array(predictions)
    
    def evaluate(self, X_test, y_test):
        """
        Evaluación manual del modelo
        """
        y_pred = self.predict(X_test)
        
        # Calcular accuracy manualmente
        correct = np.sum(y_pred == y_test)
        accuracy = correct / len(y_test)
        
        # Calcular matriz de confusión manualmente
        tp = np.sum((y_test == 1) & (y_pred == 1))
        tn = np.sum((y_test == 0) & (y_pred == 0))
        fp = np.sum((y_test == 0) & (y_pred == 1))
        fn = np.sum((y_test == 1) & (y_pred == 0))
        
        confusion_matrix = np.array([[tn, fp], [fn, tp]])
        error_rate = 1 - accuracy
        
        return accuracy, error_rate, confusion_matrix, y_pred
    
    def plot_training(self):
        """
        Visualización del entrenamiento
        """
        plt.figure(figsize=(12, 4))
        
        # Gráfico de convergencia
        plt.subplot(1, 2, 1)
        plt.plot(self.errors_history, 'b-', linewidth=2)
        plt.title('Convergencia del Perceptrón Básico')
        plt.xlabel('Época')
        plt.ylabel('Número de Errores')
        plt.grid(True, alpha=0.3)
        
        if self.converged_epoch:
            plt.axvline(x=self.converged_epoch-1, color='r', linestyle='--', 
                       label=f'Convergió: época {self.converged_epoch}')
            plt.legend()
        
        # Gráfico de pesos finales
        plt.subplot(1, 2, 2)
        features = [f'W{i+1}' for i in range(len(self.weights))]
        plt.bar(features, self.weights, alpha=0.7)
        plt.title('Pesos Finales del Perceptrón')
        plt.xticks(rotation=45)
        plt.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.show()

# FUNCIÓN ESPECÍFICA PARA PERCEPTRÓN 1
def ejecutar_perceptron_basico():
    """
    Ejecuta solo el Perceptrón 1: Básico
    """
    print("=" * 60)
    print("PERCEPTRÓN 1: IMPLEMENTACIÓN BÁSICA")
    print("=" * 60)
    
    # Cargar datos
    df = pd.read_csv('diabetes.csv')
    
    # Preprocesamiento básico
    df['chol_hdl_ratio'] = df['chol_hdl_ratio'].str.replace(',', '.').astype(float)
    df['bmi'] = df['bmi'].str.replace(',', '.').astype(float)
    df['waist_hip_ratio'] = df['waist_hip_ratio'].str.replace(',', '.').astype(float)
    df['gender'] = df['gender'].apply(lambda x: 0 if x == 'male' else 1)
    df['diabetes'] = df['diabetes'].apply(lambda x: 0 if x == 'No diabetes' else 1)
    
    # Selección de características (completas para modelo básico)
    features = [
        'cholesterol', 'glucose', 'hdl_chol', 'chol_hdl_ratio', 'age',
        'gender', 'bmi', 'systolic_bp', 'diastolic_bp', 'waist_hip_ratio'
    ]
    
    X = df[features].values
    y = df['diabetes'].values
    
    # Estandarización manual
    def standardize_data(X):
        mean = np.mean(X, axis=0)
        std = np.std(X, axis=0)
        std = np.where(std == 0, 1, std)  # Evitar división por cero
        return (X - mean) / std
    
    X_scaled = standardize_data(X)
    
    # División manual train-test (80-20)
    def manual_split(X, y, test_size=0.2, random_seed=42):
        np.random.seed(random_seed)
        n_samples = len(X)
        n_test = int(n_samples * test_size)
        
        indices = np.random.permutation(n_samples)
        test_idx = indices[:n_test]
        train_idx = indices[n_test:]
        
        return X[train_idx], X[test_idx], y[train_idx], y[test_idx]
    
    X_train, X_test, y_train, y_test = manual_split(X_scaled, y)
    
    print(f"✓ Datos cargados y preprocesados")
    print(f"✓ Conjunto de entrenamiento: {len(X_train)} muestras")
    print(f"✓ Conjunto de prueba: {len(X_test)} muestras")
    print(f"✓ Características: {len(features)}")
    print(f"✓ Distribución clases - Entrenamiento: {np.sum(y_train)==1}/{len(y_train)} diabetes")
    print(f"✓ Distribución clases - Prueba: {np.sum(y_test)==1}/{len(y_test)} diabetes")
    
    # CREAR Y ENTRENAR PERCEPTRÓN BÁSICO
    print("\n" + "=" * 40)
    print("INICIANDO ENTRENAMIENTO...")
    print("=" * 40)
    
    perceptron_basico = PerceptronBasico(learning_rate=0.01, n_iters=1000)
    perceptron_basico.fit(X_train, y_train)
    
    # EVALUAR MODELO
    print("\n" + "=" * 40)
    print("EVALUACIÓN DEL MODELO")
    print("=" * 40)
    
    accuracy, error_rate, cm, y_pred = perceptron_basico.evaluate(X_test, y_test)
    
    print(f"🔹 Precisión (Accuracy): {accuracy:.4f}")
    print(f"🔹 Error de Clasificación: {error_rate:.4f}")
    print(f"🔹 Matriz de Confusión:")
    print(f"      TN: {cm[0,0]}   FP: {cm[0,1]}")
    print(f"      FN: {cm[1,0]}   TP: {cm[1,1]}")
    
    # Información detallada
    print("\n" + "=" * 40)
    print("INFORMACIÓN DETALLADA")
    print("=" * 40)
    print(f"Pesos finales: {perceptron_basico.weights}")
    print(f"Bias final: {perceptron_basico.bias}")
    print(f"Épocas entrenadas: {len(perceptron_basico.errors_history)}")
    print(f"Época de convergencia: {perceptron_basico.converged_epoch}")
    
    # VISUALIZACIONES
    print("\n" + "=" * 40)
    print("GENERANDO GRÁFICOS...")
    print("=" * 40)
    
    perceptron_basico.plot_training()
    
    return perceptron_basico, accuracy, cm

# EJECUTAR SOLO EL PERCEPTRÓN BÁSICO
if _name_ == "_main_":
    modelo_basico, accuracy, cm = ejecutar_perceptron_basico()