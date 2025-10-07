import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

class PerceptronModificado:
    def _init_(self, learning_rate=0.5, decay_type='exponential', decay_rate=0.01, 
                 n_iters=1000, adaptive_lr=True):
        """
        PERCEPTRÓN 2: MODIFICADO
        - Tasa de aprendizaje alta (0.1-0.5)
        - Decaimiento de tasa de aprendizaje
        - Múltiples estrategias de decaimiento
        - Aprendizaje adaptativo
        """
        self.lr = learning_rate           # Tasa de aprendizaje inicial alta
        self.initial_lr = learning_rate   # Guardar tasa inicial
        self.decay_type = decay_type      # 'exponential', 'linear', 'time_based'
        self.decay_rate = decay_rate      # Tasa de decaimiento
        self.n_iters = n_iters           # Máximo de épocas
        self.adaptive_lr = adaptive_lr    # Aprendizaje adaptativo
        self.weights = None
        self.bias = None
        self.errors_history = []          # Historial de errores
        self.lr_history = []             # Historial de tasa de aprendizaje
        self.converged_epoch = None       # Época de convergencia
        self.epoch_metrics = []          # Métricas por época
    
    def calculate_learning_rate(self, epoch, errors):
        """
        Calcula la tasa de aprendizaje con decaimiento
        Diferentes estrategias de decaimiento
        """
        if not self.adaptive_lr:
            return self.initial_lr
        
        if self.decay_type == 'exponential':
            # Decaimiento exponencial: lr = lr0 * e^(-decay_rate * epoch)
            current_lr = self.initial_lr * np.exp(-self.decay_rate * epoch)
        
        elif self.decay_type == 'linear':
            # Decaimiento lineal: lr = lr0 * (1 - decay_rate * epoch)
            current_lr = self.initial_lr * (1 - self.decay_rate * epoch)
            current_lr = max(current_lr, 0.001)  # Mínimo de 0.001
        
        elif self.decay_type == 'time_based':
            # Decaimiento basado en tiempo: lr = lr0 / (1 + decay_rate * epoch)
            current_lr = self.initial_lr / (1 + self.decay_rate * epoch)
        
        elif self.decay_type == 'performance_based':
            # Decaimiento basado en rendimiento
            if len(self.errors_history) > 1:
                error_reduction = self.errors_history[-2] - errors
                if error_reduction > 0:
                    # Si mejora, mantener tasa
                    current_lr = self.initial_lr
                else:
                    # Si no mejora, reducir tasa
                    current_lr = self.initial_lr * np.exp(-self.decay_rate * epoch)
            else:
                current_lr = self.initial_lr
        
        else:
            current_lr = self.initial_lr
        
        # Asegurar que no sea negativo
        return max(current_lr, 0.001)
    
    def activation_function(self, x):
        """
        Función de activación escalón unitario
        """
        return 1 if x >= 0 else 0
    
    def fit(self, X, y):
        """
        Entrenamiento con tasa de aprendizaje adaptativa
        """
        n_samples, n_features = X.shape
        
        # Inicialización de pesos (mejor que ceros)
        self.weights = np.random.normal(0, 0.1, n_features)
        self.bias = 0
        self.errors_history = []
        self.lr_history = []
        self.epoch_metrics = []
        
        print("=== PERCEPTRÓN 2: ENTRENAMIENTO MODIFICADO ===")
        print(f"Tasa de aprendizaje inicial: {self.initial_lr}")
        print(f"Tipo de decaimiento: {self.decay_type}")
        print(f"Tasa de decaimiento: {self.decay_rate}")
        print(f"Aprendizaje adaptativo: {self.adaptive_lr}")
        print(f"Épocas máximas: {self.n_iters}")
        print(f"Características: {n_features}")
        print(f"Muestras entrenamiento: {n_samples}")
        
        best_weights = self.weights.copy()
        best_bias = self.bias
        best_error = float('inf')
        patience_counter = 0
        patience_limit = 50  # Paciencia para early stopping
        
        for epoch in range(self.n_iters):
            errors_in_epoch = 0
            current_lr = self.calculate_learning_rate(epoch, errors_in_epoch)
            
            # Mezclar datos para mejor convergencia
            indices = np.random.permutation(n_samples)
            X_shuffled = X[indices]
            y_shuffled = y[indices]
            
            for i in range(n_samples):
                # Calcular salida lineal
                linear_output = np.dot(X_shuffled[i], self.weights) + self.bias
                
                # Aplicar función de activación
                prediction = self.activation_function(linear_output)
                
                # Obtener valor real
                actual = y_shuffled[i]
                
                # Calcular error y actualizar
                error = actual - prediction
                
                if error != 0:
                    # Actualización con tasa de aprendizaje actual
                    self.weights += current_lr * error * X_shuffled[i]
                    self.bias += current_lr * error
                    errors_in_epoch += 1
            
            # Guardar historial
            self.errors_history.append(errors_in_epoch)
            self.lr_history.append(current_lr)
            
            # Guardar mejores pesos
            if errors_in_epoch < best_error:
                best_error = errors_in_epoch
                best_weights = self.weights.copy()
                best_bias = self.bias
                patience_counter = 0
            else:
                patience_counter += 1
            
            # Métricas de la época
            epoch_accuracy = 1 - (errors_in_epoch / n_samples)
            self.epoch_metrics.append({
                'epoch': epoch,
                'errors': errors_in_epoch,
                'learning_rate': current_lr,
                'accuracy': epoch_accuracy
            })
            
            # Mostrar progreso cada 50 épocas
            if epoch % 50 == 0:
                print(f"Época {epoch}: Errores = {errors_in_epoch}, LR = {current_lr:.4f}, Accuracy = {epoch_accuracy:.4f}")
            
            # Verificar convergencia
            if errors_in_epoch == 0:
                self.converged_epoch = epoch + 1
                print(f"✅ CONVERGENCIA ALCANZADA en época {self.converged_epoch}")
                break
            
            # Early stopping si no hay mejora
            if patience_counter >= patience_limit:
                print(f"🛑 EARLY STOPPING en época {epoch} (sin mejora por {patience_limit} épocas)")
                self.weights = best_weights
                self.bias = best_bias
                break
        else:
            print(f"⚠  NO CONVERGIÓ después de {self.n_iters} épocas")
            self.weights = best_weights
            self.bias = best_bias
    
    def predict(self, X):
        """
        Predicción usando los pesos entrenados
        """
        predictions = []
        
        for i in range(len(X)):
            linear_output = np.dot(X[i], self.weights) + self.bias
            prediction = self.activation_function(linear_output)
            predictions.append(prediction)
        
        return np.array(predictions)
    
    def evaluate(self, X_test, y_test):
        """
        Evaluación completa del modelo
        """
        y_pred = self.predict(X_test)
        
        # Calcular métricas
        correct = np.sum(y_pred == y_test)
        accuracy = correct / len(y_test)
        error_rate = 1 - accuracy
        
        # Matriz de confusión
        tp = np.sum((y_test == 1) & (y_pred == 1))
        tn = np.sum((y_test == 0) & (y_pred == 0))
        fp = np.sum((y_test == 0) & (y_pred == 1))
        fn = np.sum((y_test == 1) & (y_pred == 0))
        
        confusion_matrix = np.array([[tn, fp], [fn, tp]])
        
        # Métricas adicionales
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0
        f1_score = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0
        
        metrics = {
            'accuracy': accuracy,
            'error_rate': error_rate,
            'precision': precision,
            'recall': recall,
            'f1_score': f1_score,
            'confusion_matrix': confusion_matrix,
            'predictions': y_pred
        }
        
        return metrics
    
    def plot_training_analysis(self):
        """
        Análisis visual completo del entrenamiento
        """
        fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(15, 10))
        
        # 1. Convergencia de errores
        ax1.plot(self.errors_history, 'b-', linewidth=2, alpha=0.8)
        ax1.set_title('Convergencia del Perceptrón Modificado', fontsize=14, fontweight='bold')
        ax1.set_xlabel('Época')
        ax1.set_ylabel('Número de Errores')
        ax1.grid(True, alpha=0.3)
        
        if self.converged_epoch:
            ax1.axvline(x=self.converged_epoch-1, color='r', linestyle='--', 
                       label=f'Convergió: época {self.converged_epoch}')
            ax1.legend()
        
        # 2. Evolución de la tasa de aprendizaje
        ax2.plot(self.lr_history, 'g-', linewidth=2, alpha=0.8)
        ax2.set_title('Evolución de la Tasa de Aprendizaje', fontsize=14, fontweight='bold')
        ax2.set_xlabel('Época')
        ax2.set_ylabel('Tasa de Aprendizaje')
        ax2.grid(True, alpha=0.3)
        
        # 3. Precisión por época
        accuracies = [metric['accuracy'] for metric in self.epoch_metrics]
        ax3.plot(accuracies, 'purple', linewidth=2, alpha=0.8)
        ax3.set_title('Precisión durante el Entrenamiento', fontsize=14, fontweight='bold')
        ax3.set_xlabel('Época')
        ax3.set_ylabel('Precisión')
        ax3.grid(True, alpha=0.3)
        ax3.set_ylim(0, 1)
        
        # 4. Pesos finales
        features = [f'W{i+1}' for i in range(len(self.weights))]
        bars = ax4.bar(features, self.weights, alpha=0.7, color='orange')
        ax4.set_title('Pesos Finales del Modelo', fontsize=14, fontweight='bold')
        ax4.set_xticklabels(features, rotation=45)
        ax4.grid(True, alpha=0.3)
        
        # Añadir valores en las barras
        for bar in bars:
            height = bar.get_height()
            ax4.text(bar.get_x() + bar.get_width()/2., height,
                   f'{height:.3f}', ha='center', va='bottom', fontsize=8)
        
        plt.tight_layout()
        plt.show()
        
        # Gráfico adicional: Comparación Error vs Learning Rate
        plt.figure(figsize=(12, 4))
        
        plt.subplot(1, 2, 1)
        plt.plot(self.errors_history, 'b-', label='Errores', alpha=0.7)
        plt.xlabel('Época')
        plt.ylabel('Errores', color='b')
        plt.tick_params(axis='y', labelcolor='b')
        plt.grid(True, alpha=0.3)
        plt.legend(loc='upper left')
        
        ax2 = plt.gca().twinx()
        ax2.plot(self.lr_history, 'r-', label='Tasa Aprendizaje', alpha=0.7)
        ax2.set_ylabel('Tasa Aprendizaje', color='r')
        ax2.tick_params(axis='y', labelcolor='r')
        ax2.legend(loc='upper right')
        
        plt.title('Relación: Errores vs Tasa de Aprendizaje', fontweight='bold')
        
        plt.subplot(1, 2, 2)
        # Distribución de magnitudes de pesos
        weights_magnitude = np.abs(self.weights)
        plt.bar(features, weights_magnitude, alpha=0.7, color='green')
        plt.title('Magnitud de los Pesos', fontweight='bold')
        plt.xticks(rotation=45)
        plt.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.show()

# FUNCIÓN PARA EJECUTAR PERCEPTRÓN 2
def ejecutar_perceptron_modificado(config=None):
    """
    Ejecuta el Perceptrón 2 con diferentes configuraciones
    """
    if config is None:
        config = {
            'learning_rate': 0.5,
            'decay_type': 'exponential',
            'decay_rate': 0.01,
            'adaptive_lr': True
        }
    
    print("=" * 70)
    print("PERCEPTRÓN 2: TASA DE APRENDIZAJE ADAPTATIVA CON DECAIMIENTO")
    print("=" * 70)
    
    # Cargar datos
    df = pd.read_csv('diabetes.csv')
    
    # Preprocesamiento
    df['chol_hdl_ratio'] = df['chol_hdl_ratio'].str.replace(',', '.').astype(float)
    df['bmi'] = df['bmi'].str.replace(',', '.').astype(float)
    df['waist_hip_ratio'] = df['waist_hip_ratio'].str.replace(',', '.').astype(float)
    df['gender'] = df['gender'].apply(lambda x: 0 if x == 'male' else 1)
    df['diabetes'] = df['diabetes'].apply(lambda x: 0 if x == 'No diabetes' else 1)
    
    # Selección de características
    features = [
        'cholesterol', 'glucose', 'hdl_chol', 'chol_hdl_ratio', 'age',
        'gender', 'bmi', 'systolic_bp', 'diastolic_bp', 'waist_hip_ratio'
    ]
    
    X = df[features].values
    y = df['diabetes'].values
    
    # Estandarización
    def standardize_data(X):
        mean = np.mean(X, axis=0)
        std = np.std(X, axis=0)
        std = np.where(std == 0, 1, std)
        return (X - mean) / std
    
    X_scaled = standardize_data(X)
    
    # División manual train-test
    def manual_split(X, y, test_size=0.2, random_seed=42):
        np.random.seed(random_seed)
        n_samples = len(X)
        n_test = int(n_samples * test_size)
        
        indices = np.random.permutation(n_samples)
        test_idx = indices[:n_test]
        train_idx = indices[n_test:]
        
        return X[train_idx], X[test_idx], y[train_idx], y[test_idx]
    
    X_train, X_test, y_train, y_test = manual_split(X_scaled, y)
    
    print("✓ CONFIGURACIÓN DEL MODELO:")
    print(f"  • Tasa aprendizaje inicial: {config['learning_rate']}")
    print(f"  • Tipo decaimiento: {config['decay_type']}")
    print(f"  • Tasa decaimiento: {config['decay_rate']}")
    print(f"  • Aprendizaje adaptativo: {config['adaptive_lr']}")
    
    print(f"\n✓ DATOS:")
    print(f"  • Entrenamiento: {len(X_train)} muestras")
    print(f"  • Prueba: {len(X_test)} muestras")
    print(f"  • Diabetes en entrenamiento: {np.sum(y_train)}/{len(y_train)}")
    print(f"  • Diabetes en prueba: {np.sum(y_test)}/{len(y_test)}")
    
    # CREAR Y ENTRENAR PERCEPTRÓN MODIFICADO
    print("\n" + "=" * 50)
    print("INICIANDO ENTRENAMIENTO CON TASA ADAPTATIVA...")
    print("=" * 50)
    
    perceptron_mod = PerceptronModificado(
        learning_rate=config['learning_rate'],
        decay_type=config['decay_type'],
        decay_rate=config['decay_rate'],
        adaptive_lr=config['adaptive_lr'],
        n_iters=1000
    )
    
    perceptron_mod.fit(X_train, y_train)
    
    # EVALUAR MODELO
    print("\n" + "=" * 50)
    print("EVALUACIÓN DEL MODELO MODIFICADO")
    print("=" * 50)
    
    metrics = perceptron_mod.evaluate(X_test, y_test)
    cm = metrics['confusion_matrix']
    
    print("📊 MÉTRICAS DE RENDIMIENTO:")
    print(f"  • Precisión (Accuracy): {metrics['accuracy']:.4f}")
    print(f"  • Error de Clasificación: {metrics['error_rate']:.4f}")
    print(f"  • Precisión (Precision): {metrics['precision']:.4f}")
    print(f"  • Sensibilidad (Recall): {metrics['recall']:.4f}")
    print(f"  • Puntuación F1: {metrics['f1_score']:.4f}")
    
    print(f"\n📋 MATRIZ DE CONFUSIÓN:")
    print(f"      TN: {cm[0,0]}   FP: {cm[0,1]}")
    print(f"      FN: {cm[1,0]}   TP: {cm[1,1]}")
    
    # INFORMACIÓN DETALLADA
    print("\n" + "=" * 50)
    print("INFORMACIÓN DEL ENTRENAMIENTO")
    print("=" * 50)
    print(f"Épocas entrenadas: {len(perceptron_mod.errors_history)}")
    print(f"Época de convergencia: {perceptron_mod.converged_epoch}")
    print(f"Tasa aprendizaje final: {perceptron_mod.lr_history[-1]:.6f}")
    print(f"Error mínimo alcanzado: {min(perceptron_mod.errors_history)}")
    
    # VISUALIZACIONES
    print("\n" + "=" * 50)
    print("GENERANDO ANÁLISIS VISUAL...")
    print("=" * 50)
    
    perceptron_mod.plot_training_analysis()
    
    return perceptron_mod, metrics

# COMPARAR DIFERENTES CONFIGURACIONES
def comparar_configuraciones():
    """
    Compara diferentes configuraciones de tasa de aprendizaje
    """
    configuraciones = [
        {
            'name': 'Alta tasa sin decaimiento',
            'learning_rate': 0.5,
            'decay_type': 'none',
            'decay_rate': 0.0,
            'adaptive_lr': False
        },
        {
            'name': 'Tasa media con decaimiento exponencial',
            'learning_rate': 0.3,
            'decay_type': 'exponential',
            'decay_rate': 0.01,
            'adaptive_lr': True
        },
        {
            'name': 'Tasa alta con decaimiento lineal',
            'learning_rate': 0.5,
            'decay_type': 'linear',
            'decay_rate': 0.005,
            'adaptive_lr': True
        },
        {
            'name': 'Tasa baja estable',
            'learning_rate': 0.1,
            'decay_type': 'none',
            'decay_rate': 0.0,
            'adaptive_lr': False
        }
    ]
    
    resultados = []
    
    print("🧪 COMPARANDO CONFIGURACIONES DE TASA DE APRENDIZAJE")
    print("=" * 70)
    
    for config in configuraciones:
        print(f"\n🔍 Probando: {config['name']}")
        print("-" * 50)
        
        modelo, metrics = ejecutar_perceptron_modificado(config)
        
        resultados.append({
            'config_name': config['name'],
            'learning_rate': config['learning_rate'],
            'decay_type': config['decay_type'],
            'accuracy': metrics['accuracy'],
            'f1_score': metrics['f1_score'],
            'converged_epoch': modelo.converged_epoch,
            'final_errors': modelo.errors_history[-1] if modelo.errors_history else -1
        })
    
    # Mostrar comparativa
    print("\n" + "=" * 70)
    print("📈 COMPARATIVA FINAL DE CONFIGURACIONES")
    print("=" * 70)
    
    for resultado in resultados:
        print(f"\n{resultado['config_name']}:")
        print(f"  • Precisión: {resultado['accuracy']:.4f}")
        print(f"  • F1-Score: {resultado['f1_score']:.4f}")
        print(f"  • Época convergencia: {resultado['converged_epoch']}")
        print(f"  • Errores finales: {resultado['final_errors']}")
    
    return resultados

# EJECUTAR PERCEPTRÓN 2
if _name_ == "_main_":
    # Ejecutar una configuración específica
    modelo, metrics = ejecutar_perceptron_modificado()
    
    # Opcional: Comparar múltiples configuraciones
    # resultados = comparar_configuraciones()