import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

class PerceptronCaracteristicas:
    def __init__(self, learning_rate=0.01, n_iters=1000):
        """
        PERCEPTRÓN 3: VARIACIÓN DE CARACTERÍSTICAS
        - Diferente conjunto de características
        - Transformación de features
        - Selección estratégica de variables
        """
        self.lr = learning_rate
        self.n_iters = n_iters
        self.weights = None
        self.bias = None
        self.errors_history = []
        self.converged_epoch = None
        self.feature_names = []  # Nombres de características usadas
    
    def activation_function(self, x):
        """
        Función de activación escalón unitario
        """
        return 1 if x >= 0 else 0
    
    def fit(self, X, y, feature_names=None):
        """
        Entrenamiento con diferentes características
        """
        n_samples, n_features = X.shape
        
        # Guardar nombres de características si se proporcionan
        if feature_names is not None:
            self.feature_names = feature_names
        
        # 1. INICIALIZACIÓN
        self.weights = np.zeros(n_features)
        self.bias = 0
        self.errors_history = []
        
        print("=== PERCEPTRÓN 3: VARIACIÓN DE CARACTERÍSTICAS ===")
        print(f"Tasa de aprendizaje: {self.lr}")
        print(f"Épocas máximas: {self.n_iters}")
        print(f"Características seleccionadas: {n_features}")
        if self.feature_names:
            print(f"Features: {', '.join(self.feature_names)}")
        print(f"Muestras entrenamiento: {n_samples}")
        
        # 2. ENTRENAMIENTO
        for epoch in range(self.n_iters):
            errors_in_epoch = 0
            
            # Iterar sobre cada muestra
            for i in range(n_samples):
                linear_output = np.dot(X[i], self.weights) + self.bias
                prediction = self.activation_function(linear_output)
                actual = y[i]
                error = actual - prediction
                
                if error != 0:
                    self.weights += self.lr * error * X[i]
                    self.bias += self.lr * error
                    errors_in_epoch += 1
            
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
        Evaluación del modelo
        """
        y_pred = self.predict(X_test)
        
        # Calcular métricas manualmente
        correct = np.sum(y_pred == y_test)
        accuracy = correct / len(y_test)
        
        tp = np.sum((y_test == 1) & (y_pred == 1))
        tn = np.sum((y_test == 0) & (y_pred == 0))
        fp = np.sum((y_test == 0) & (y_pred == 1))
        fn = np.sum((y_test == 1) & (y_pred == 0))
        
        confusion_matrix = np.array([[tn, fp], [fn, tp]])
        error_rate = 1 - accuracy
        
        return accuracy, error_rate, confusion_matrix, y_pred
    
    def plot_feature_importance(self):
        """
        Visualización de la importancia de características basada en pesos
        """
        if not self.feature_names:
            self.feature_names = [f'Feature_{i+1}' for i in range(len(self.weights))]
        
        plt.figure(figsize=(12, 6))
        
        # Gráfico de importancia de características (valor absoluto de pesos)
        importance = np.abs(self.weights)
        
        plt.subplot(1, 2, 1)
        bars = plt.barh(self.feature_names, importance, alpha=0.7, color='green')
        plt.title('Importancia de Características\n(Valor Absoluto de Pesos)')
        plt.xlabel('Importancia (|Peso|)')
        plt.grid(True, alpha=0.3, axis='x')
        
        # Añadir valores en las barras
        for bar in bars:
            width = bar.get_width()
            plt.text(width, bar.get_y() + bar.get_height()/2, 
                    f'{width:.4f}', ha='left', va='center', fontsize=8)
        
        # Gráfico de pesos reales (positivos y negativos)
        plt.subplot(1, 2, 2)
        colors = ['red' if w < 0 else 'blue' for w in self.weights]
        bars = plt.bar(self.feature_names, self.weights, alpha=0.7, color=colors)
        plt.title('Pesos Finales por Característica')
        plt.ylabel('Valor del Peso')
        plt.xticks(rotation=45)
        plt.grid(True, alpha=0.3, axis='y')
        plt.axhline(y=0, color='black', linestyle='-', alpha=0.8)
        
        # Añadir valores en las barras
        for bar in bars:
            height = bar.get_height()
            va = 'bottom' if height >= 0 else 'top'
            plt.text(bar.get_x() + bar.get_width()/2, height, 
                    f'{height:.4f}', ha='center', va=va, fontsize=8)
        
        plt.tight_layout()
        plt.show()
    
    def plot_training(self):
        """
        Visualización del entrenamiento
        """
        plt.figure(figsize=(10, 4))
        
        plt.plot(self.errors_history, 'g-', linewidth=2, label='Perceptrón Características')
        plt.title('Convergencia - Perceptrón con Variación de Características')
        plt.xlabel('Época')
        plt.ylabel('Número de Errores')
        plt.grid(True, alpha=0.3)
        
        if self.converged_epoch:
            plt.axvline(x=self.converged_epoch-1, color='r', linestyle='--', 
                       label=f'Convergió: época {self.converged_epoch}')
        
        plt.legend()
        plt.show()

# FUNCIONES PARA DIFERENTES ESTRATEGIAS DE CARACTERÍSTICAS
def crear_caracteristicas_minimas(df):
    """
    ESTRATEGIA 1: Características mínimas (solo las más relevantes)
    """
    print("🔹 Estrategia: CARACTERÍSTICAS MÍNIMAS")
    print("   - Solo las 3 características más relevantes clínicamente")
    
    features = ['glucose', 'bmi', 'age']  # Características mínimas pero informativas
    
    X = df[features].values
    feature_names = features
    
    return X, feature_names

def crear_caracteristicas_completas(df):
    """
    ESTRATEGIA 2: Todas las características disponibles
    """
    print("🔹 Estrategia: TODAS LAS CARACTERÍSTICAS")
    print("   - Incluye todas las variables disponibles")
    
    features = [
        'cholesterol', 'glucose', 'hdl_chol', 'chol_hdl_ratio', 'age',
        'gender', 'bmi', 'systolic_bp', 'diastolic_bp', 'waist_hip_ratio'
    ]
    
    X = df[features].values
    feature_names = features
    
    return X, feature_names

def crear_caracteristicas_transformadas(df):
    """
    ESTRATEGIA 3: Características transformadas e ingeniería de features
    """
    print("🔹 Estrategia: CARACTERÍSTICAS TRANSFORMADAS")
    print("   - Ingeniería de características y transformaciones")
    
    # Crear nuevas características derivadas
    df = df.copy()
    
    # 1. Características originales seleccionadas
    features_selected = ['glucose', 'bmi', 'age', 'systolic_bp', 'chol_hdl_ratio']
    
    # 2. Transformaciones polinómicas
    df['glucose_squared'] = df['glucose'] ** 2
    df['bmi_age_interaction'] = df['bmi'] * df['age']
    df['bp_ratio'] = df['systolic_bp'] / (df['diastolic_bp'] + 1)  # +1 para evitar división por 0
    
    # 3. Características categóricas derivadas
    df['high_glucose'] = (df['glucose'] > df['glucose'].median()).astype(int)
    df['high_bmi'] = (df['bmi'] > 30).astype(int)  # Umbral de obesidad
    df['age_group'] = pd.cut(df['age'], bins=[0, 35, 50, 100], labels=[0, 1, 2]).astype(int)
    
    # 4. Combinación de características
    df['metabolic_risk'] = (df['glucose'] * df['bmi'] * df['chol_hdl_ratio']) / 1000
    
    # Características finales transformadas
    features_transformed = [
        'glucose', 'bmi', 'age', 'systolic_bp', 'chol_hdl_ratio',
        'glucose_squared', 'bmi_age_interaction', 'bp_ratio',
        'high_glucose', 'high_bmi', 'age_group', 'metabolic_risk'
    ]
    
    X = df[features_transformed].values
    feature_names = features_transformed
    
    return X, feature_names

def crear_caracteristicas_correlacionadas(df, target_corr_threshold=0.1):
    """
    ESTRATEGIA 4: Características basadas en correlación con el target
    """
    print("🔹 Estrategia: CARACTERÍSTICAS POR CORRELACIÓN")
    print(f"   - Selección basada en correlación (umbral: {target_corr_threshold})")
    
    # Calcular correlación con la variable objetivo
    df_numeric = df.select_dtypes(include=[np.number])
    correlation_with_target = df_numeric.corr()['diabetes'].abs().sort_values(ascending=False)
    
    # Seleccionar características con correlación significativa
    significant_features = correlation_with_target[correlation_with_target > target_corr_threshold].index
    significant_features = significant_features[significant_features != 'diabetes']  # Remover target
    
    print(f"   - Características seleccionadas: {list(significant_features)}")
    print(f"   - Correlaciones: {correlation_with_target[significant_features].to_dict()}")
    
    X = df[significant_features].values
    feature_names = list(significant_features)
    
    return X, feature_names

def crear_caracteristicas_interacciones(df):
    """
    ESTRATEGIA 5: Características de interacción
    """
    print("🔹 Estrategia: CARACTERÍSTICAS DE INTERACCIÓN")
    print("   - Enfoque en interacciones entre variables clave")
    
    df = df.copy()
    
    # Interacciones clínicamente relevantes
    df['glucose_bmi_interaction'] = df['glucose'] * df['bmi']
    df['age_bp_interaction'] = df['age'] * df['systolic_bp']
    df['lipid_glucose_interaction'] = df['chol_hdl_ratio'] * df['glucose']
    df['bmi_waist_interaction'] = df['bmi'] * df['waist_hip_ratio']
    
    # Características base + interacciones
    features_interaction = [
        'glucose', 'bmi', 'age', 'chol_hdl_ratio', 'systolic_bp',
        'glucose_bmi_interaction', 'age_bp_interaction', 
        'lipid_glucose_interaction', 'bmi_waist_interaction'
    ]
    
    X = df[features_interaction].values
    feature_names = features_interaction
    
    return X, feature_names

# FUNCIÓN PRINCIPAL PARA PERCEPTRÓN 3
def ejecutar_perceptron_caracteristicas(estrategia, X_train, X_test, y_train, y_test, feature_names):
    """
    Ejecuta el Perceptrón 3 con diferentes estrategias de características
    """
    print("\n" + "=" * 70)
    print(f"PERCEPTRÓN 3: VARIACIÓN DE CARACTERÍSTICAS - {estrategia.upper()}")
    print("=" * 70)
    
    # CREAR Y ENTRENAR PERCEPTRÓN CON CARACTERÍSTICAS ESPECÍFICAS
    print("\n" + "=" * 40)
    print("INICIANDO ENTRENAMIENTO...")
    print("=" * 40)
    
    perceptron_caracteristicas = PerceptronCaracteristicas(learning_rate=0.01, n_iters=1000)
    perceptron_caracteristicas.fit(X_train, y_train, feature_names=feature_names)
    
    # EVALUAR MODELO
    print("\n" + "=" * 40)
    print("EVALUACIÓN DEL MODELO")
    print("=" * 40)
    
    accuracy, error_rate, cm, y_pred = perceptron_caracteristicas.evaluate(X_test, y_test)
    
    print(f"🔹 Precisión (Accuracy): {accuracy:.4f}")
    print(f"🔹 Error de Clasificación: {error_rate:.4f}")
    print(f"🔹 Matriz de Confusión:")
    print(f"      TN: {cm[0,0]}   FP: {cm[0,1]}")
    print(f"      FN: {cm[1,0]}   TP: {cm[1,1]}")
    print(f"🔹 Número de características: {len(feature_names)}")
    
    # VISUALIZACIONES
    print("\n" + "=" * 40)
    print("GENERANDO GRÁFICOS...")
    print("=" * 40)
    
    perceptron_caracteristicas.plot_training()
    perceptron_caracteristicas.plot_feature_importance()
    
    return perceptron_caracteristicas, accuracy, cm, len(feature_names)

# FUNCIÓN PARA COMPARAR TODAS LAS ESTRATEGIAS
def comparar_estrategias_caracteristicas(resultados):
    """
    Compara el desempeño de todas las estrategias de características
    """
    print("\n" + "=" * 80)
    print("COMPARACIÓN FINAL: IMPACTO DE LA SELECCIÓN DE CARACTERÍSTICAS")
    print("=" * 80)
    
    # Crear tabla comparativa
    comparacion = []
    for estrategia, (perceptron, accuracy, cm, n_features) in resultados.items():
        comparacion.append({
            'Estrategia': estrategia,
            'Accuracy': accuracy,
            'N_Features': n_features,
            'Épocas': len(perceptron.errors_history),
            'Convergió': 'Sí' if perceptron.converged_epoch else 'No',
            'TN': cm[0,0],
            'FP': cm[0,1],
            'FN': cm[1,0],
            'TP': cm[1,1]
        })
    
    df_comparacion = pd.DataFrame(comparacion)
    
    # Mostrar tabla
    print("\n📊 RESUMEN COMPARATIVO:")
    print(df_comparacion.round(4))
    
    # Gráfico comparativo
    plt.figure(figsize=(14, 8))
    
    # 1. Accuracy por estrategia
    plt.subplot(2, 2, 1)
    bars = plt.bar(df_comparacion['Estrategia'], df_comparacion['Accuracy'], 
                   color=['blue', 'green', 'red', 'orange', 'purple'], alpha=0.7)
    plt.title('Accuracy por Estrategia de Características')
    plt.ylabel('Accuracy')
    plt.xticks(rotation=45)
    plt.grid(True, alpha=0.3, axis='y')
    
    # Añadir valores en las barras
    for bar in bars:
        height = bar.get_height()
        plt.text(bar.get_x() + bar.get_width()/2, height, 
                f'{height:.4f}', ha='center', va='bottom')
    
    # 2. Número de características vs Accuracy
    plt.subplot(2, 2, 2)
    plt.scatter(df_comparacion['N_Features'], df_comparacion['Accuracy'], 
                s=100, alpha=0.7)
    for i, row in df_comparacion.iterrows():
        plt.annotate(row['Estrategia'], (row['N_Features'], row['Accuracy']),
                    xytext=(5, 5), textcoords='offset points', fontsize=8)
    plt.title('Relación: Número de Features vs Accuracy')
    plt.xlabel('Número de Características')
    plt.ylabel('Accuracy')
    plt.grid(True, alpha=0.3)
    
    # 3. Épocas de entrenamiento
    plt.subplot(2, 2, 3)
    plt.bar(df_comparacion['Estrategia'], df_comparacion['Épocas'], 
            color='lightblue', alpha=0.7)
    plt.title('Épocas de Entrenamiento por Estrategia')
    plt.ylabel('Épocas')
    plt.xticks(rotation=45)
    plt.grid(True, alpha=0.3, axis='y')
    
    # 4. Mejor estrategia destacada
    mejor_idx = df_comparacion['Accuracy'].idxmax()
    mejor_estrategia = df_comparacion.loc[mejor_idx]
    
    plt.subplot(2, 2, 4)
    metrics = ['TN', 'FP', 'FN', 'TP']
    valores = [mejor_estrategia[metric] for metric in metrics]
    plt.bar(metrics, valores, color=['green', 'red', 'red', 'green'], alpha=0.7)
    plt.title(f'Matriz Confusión - Mejor: {mejor_estrategia["Estrategia"]}\nAccuracy: {mejor_estrategia["Accuracy"]:.4f}')
    plt.ylabel('Cantidad')
    plt.grid(True, alpha=0.3, axis='y')
    
    plt.tight_layout()
    plt.show()
    
    # Conclusiones
    print("\n🎯 CONCLUSIONES:")
    print(f"   • MEJOR ESTRATEGIA: {mejor_estrategia['Estrategia']} (Accuracy: {mejor_estrategia['Accuracy']:.4f})")
    print(f"   • Número de características de la mejor estrategia: {mejor_estrategia['N_Features']}")
    print(f"   • ¿Más características = mejor accuracy?: {'Sí' if df_comparacion['N_Features'].corr(df_comparacion['Accuracy']) > 0 else 'No'}")
    
    return df_comparacion

# EJECUTAR PERCEPTRÓN 3 CON TODAS LAS ESTRATEGIAS
def ejecutar_perceptron_variacion_caracteristicas():
    """
    Función principal para ejecutar todas las variaciones de características
    """
    # Cargar y preprocesar datos base
    df = pd.read_csv('diabetes.csv')
    
    # Preprocesamiento básico
    df['chol_hdl_ratio'] = df['chol_hdl_ratio'].str.replace(',', '.').astype(float)
    df['bmi'] = df['bmi'].str.replace(',', '.').astype(float)
    df['waist_hip_ratio'] = df['waist_hip_ratio'].str.replace(',', '.').astype(float)
    df['gender'] = df['gender'].apply(lambda x: 0 if x == 'male' else 1)
    df['diabetes'] = df['diabetes'].apply(lambda x: 0 if x == 'No diabetes' else 1)
    
    # Función de estandarización
    def standardize_data(X):
        mean = np.mean(X, axis=0)
        std = np.std(X, axis=0)
        std = np.where(std == 0, 1, std)
        return (X - mean) / std
    
    # Función de división de datos
    def manual_split(X, y, test_size=0.2, random_seed=42):
        np.random.seed(random_seed)
        n_samples = len(X)
        n_test = int(n_samples * test_size)
        indices = np.random.permutation(n_samples)
        test_idx = indices[:n_test]
        train_idx = indices[n_test:]
        return X[train_idx], X[test_idx], y[train_idx], y[test_idx]
    
    # Definir estrategias
    estrategias = {
        'minimas': crear_caracteristicas_minimas,
        'completas': crear_caracteristicas_completas,
        'transformadas': crear_caracteristicas_transformadas,
        'correlacion': crear_caracteristicas_correlacionadas,
        'interacciones': crear_caracteristicas_interacciones
    }
    
    resultados = {}
    
    # Probar cada estrategia
    for nombre_estrategia, funcion_estrategia in estrategias.items():
        try:
            print(f"\n{'#' * 80}")
            print(f"PROBANDO ESTRATEGIA: {nombre_estrategia.upper()}")
            print(f"{'#' * 80}")
            
            # Crear características según la estrategia
            X, feature_names = funcion_estrategia(df)
            
            # Estandarizar
            X_scaled = standardize_data(X)
            
            # Dividir datos
            X_train, X_test, y_train, y_test = manual_split(X_scaled, df['diabetes'].values)
            
            # Ejecutar perceptrón
            perceptron, accuracy, cm, n_features = ejecutar_perceptron_caracteristicas(
                nombre_estrategia, X_train, X_test, y_train, y_test, feature_names
            )
            
            resultados[nombre_estrategia] = (perceptron, accuracy, cm, n_features)
            
        except Exception as e:
            print(f"❌ Error en estrategia {nombre_estrategia}: {e}")
            continue
    
    # Comparar todas las estrategias
    if resultados:
        df_comparacion = comparar_estrategias_caracteristicas(resultados)
        return resultados, df_comparacion
    else:
        print("❌ No se pudo ejecutar ninguna estrategia")
        return None, None

# EJECUTAR PERCEPTRÓN 3
if __name__ == "__main__":
    resultados, comparacion = ejecutar_perceptron_variacion_caracteristicas()