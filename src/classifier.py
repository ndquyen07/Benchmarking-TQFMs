import numpy as np
from qiskit.quantum_info import Statevector

class QuantumClassifier:
    def __init__(self):
        self.rhoA = None
        self.rhoB = None
        self.circuit = None
        self.theta_params = None
    
    @staticmethod
    def create_pure_state(X, theta_params, circuit):

        n_samples = X.shape[0]
        n_features = X.shape[1]
        
        all_params = list(circuit.parameters)
        data_params = all_params[:n_features]
        theta_params_list = all_params[n_features:]
        

        theta_dict = {k: float(v) for k, v in zip(theta_params_list, theta_params)}
        
        rhos = []
        for i in range(n_samples):
            param_dict = theta_dict.copy()
            for k, param_obj in enumerate(data_params):
                param_dict[param_obj] = float(X[i, k])

            bound_circuit = circuit.assign_parameters(param_dict)
            sv = Statevector(bound_circuit).data
            
            rho = np.outer(sv, np.conj(sv))
            rhos.append(rho)
        
        return np.array(rhos)


    def fit(self, rhos, circuit, theta):
        self.rhos = rhos
        self.circuit = circuit
        self.theta_params = theta


    def predict(self, X_test, metric='trace_distance'):

        rho_test = self.create_pure_state(X_test, self.theta_params, self.circuit)
        
        predictions = []
        for i in range(len(rho_test)):
            scores = []
            rho_x = rho_test[i]
            
            if metric == 'trace_distance':
                for i in range(len(self.rhos)):
                    score = -0.5 * np.sum(np.abs(np.linalg.eigh(rho_x - self.rhos[i])[0]))
                    scores.append(score)
            elif metric == 'hilbert_schmidt':
                for i in range(len(self.rhos)):
                    score = np.trace(rho_x @ self.rhos[i]).real - np.trace(self.rhos[i] @ self.rhos[i]).real
                    scores.append(score)
            elif metric == 'overlap':
                for i in range(len(self.rhos)):
                    score = np.trace(rho_x @ self.rhos[i]).real
                    scores.append(score)

            predictions.append(scores.index(max(scores)))
        return np.array(predictions)
    
    
    def score(self, X_test, y_test, metric='trace_distance'):
        y_pred = self.predict(X_test, metric=metric)
        accuracy = np.mean(y_pred == y_test)
        return accuracy


class ShotQuantumClassifier:
    """QuantumClassifier with Tr(rho_x rho_c) estimated by inversion tests against the class samples.

    Supports the 'overlap' and 'hilbert_schmidt' metrics; the trace distance cannot be estimated from
    overlaps |<psi|phi>|^2 alone.
    """

    def __init__(self, sampler=None, shots=1024, noise_model=None):
        from src.shot_simulation import create_sampler

        self.sampler = sampler if sampler is not None else create_sampler(shots, noise_model=noise_model)
        self.class_samples = None
        self.class_purities = None
        self.circuit = None
        self.theta_params = None

    def _bound_circuit(self, n_features):
        data_params = list(self.circuit.parameters)[:n_features]
        theta_params_list = list(self.circuit.parameters)[n_features:]
        theta_dict = {p: float(v) for p, v in zip(theta_params_list, self.theta_params)}
        return self.circuit.assign_parameters(theta_dict), data_params

    def fit(self, class_samples, circuit, theta):
        """class_samples: list of (n_c, n_features) arrays, one per class in label order."""
        from src.shot_simulation import kernel_matrix_from_bound_circuit

        self.class_samples = class_samples
        self.circuit = circuit
        self.theta_params = theta
        # Tr(rho_c^2), needed by the hilbert_schmidt metric
        circuit_with_theta, data_params = self._bound_circuit(class_samples[0].shape[1])
        self.class_purities = [
            float(np.mean(kernel_matrix_from_bound_circuit(circuit_with_theta, data_params, s, s, self.sampler)))
            for s in class_samples
        ]

    def predict(self, X_test, metric='overlap'):
        from src.shot_simulation import kernel_matrix_from_bound_circuit

        if metric not in ('overlap', 'hilbert_schmidt'):
            raise ValueError(f"Unknown metric for ShotQuantumClassifier: {metric}")
        circuit_with_theta, data_params = self._bound_circuit(X_test.shape[1])
        # scores[i, c] = Tr(rho_x_i rho_c) = mean overlap of x_i with the samples of class c
        scores = np.stack([
            kernel_matrix_from_bound_circuit(circuit_with_theta, data_params, X_test, s, self.sampler).mean(axis=1)
            for s in self.class_samples
        ], axis=1)
        if metric == 'hilbert_schmidt':
            scores = scores - np.array(self.class_purities)
        return np.argmax(scores, axis=1)

    def score(self, X_test, y_test, metric='overlap'):
        return np.mean(self.predict(X_test, metric=metric) == y_test)


class ClassicalClassifier:
    @staticmethod
    def evaluate_model(kernel_train, kernel_test, y_train, y_test):
        from sklearn.svm import SVC
        from sklearn.model_selection import GridSearchCV
        
        # Use GridSearchCV to select optimal C parameter
        c_values = [0.001, 0.01, 0.1, 1.0, 10.0, 20.0, 30.0, 40.0, 50.0,
                    60.0, 70.0, 80.0, 90.0, 100.0, 200.0, 300.0, 400.0,
                    500.0, 600.0, 700.0, 800.0, 900.0, 1000.0]
        param_grid = {'C': c_values}
        
        svc = SVC(kernel='precomputed')
        grid_search = GridSearchCV(svc, param_grid, cv=5, scoring='accuracy')
        grid_search.fit(kernel_train, y_train)
        
        # Get the best model and parameters
        best_model = grid_search.best_estimator_
        best_c = grid_search.best_params_['C']
        best_score = grid_search.best_score_
        
        # Evaluate on test set with best model
        test_acc = best_model.score(kernel_test, y_test)
        
        return best_score, test_acc, best_model, best_c


    @staticmethod
    def calculate_accuracy_fix(kernel_train, kernel_val, y_train, y_val):
        from sklearn.svm import SVC
            
        svc = SVC(kernel='precomputed', C=1.0)
        svc.fit(kernel_train, y_train)

        train_acc = svc.score(kernel_train, y_train)
        val_acc = svc.score(kernel_val, y_val)
        
        return train_acc, val_acc
