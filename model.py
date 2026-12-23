"""
A fully-connected regression network written with LOW-LEVEL TensorFlow ops
(tf.Variable, tf.matmul, tf.nn.*, tf.GradientTape) instead of model.fit(),
so every step of the forward pass, loss and gradient update is visible.

Forward pass for layer l:      a_l = f( a_{l-1} @ W_l + b_l )
Output layer (linear):         y_hat = a_{L-1} @ W_L + b_L
Loss (MSE):                    L = (1/N) * sum_i (y_i - y_hat_i)^2
Update (Adam):                 theta <- theta - lr * m_hat / (sqrt(v_hat) + eps)
"""
import numpy as np
import tensorflow as tf

ACTIVATIONS = {"relu": tf.nn.relu, "tanh": tf.nn.tanh,
               "elu": tf.nn.elu, "sigmoid": tf.nn.sigmoid}


class MLPRegressor(tf.Module):
    def __init__(self, n_features, hidden=(64, 32), activation="relu",
                 l2=0.0, seed=42, name=None):
        super().__init__(name=name)
        self.n_features = n_features
        self.act = ACTIVATIONS[activation]
        self.l2 = l2
        g = tf.random.Generator.from_seed(seed)
        sizes = [n_features, *hidden, 1]
        self.W, self.b = [], []
        for i, (fan_in, fan_out) in enumerate(zip(sizes[:-1], sizes[1:])):
            # He init for ReLU-family: Var(W) = 2/fan_in ; Glorot for tanh/sigmoid: 1/fan_in
            gain = 2.0 if activation in ("relu", "elu") else 1.0
            std = np.sqrt(gain / fan_in)
            self.W.append(tf.Variable(g.normal([fan_in, fan_out], stddev=std), name=f"W{i}"))
            self.b.append(tf.Variable(tf.zeros([fan_out]), name=f"b{i}"))

    @tf.function(reduce_retracing=True)
    def __call__(self, x):
        tf.debugging.assert_equal(tf.shape(x)[-1], self.n_features,
                                  message="Input feature dimension mismatch")
        a = x
        for W, b in zip(self.W[:-1], self.b[:-1]):
            a = self.act(tf.matmul(a, W) + b)          # hidden layers
        return tf.matmul(a, self.W[-1]) + self.b[-1]   # linear output (regression)

    def n_params(self):
        return int(sum(np.prod(v.shape) for v in self.trainable_variables))


def mse_loss(y_true, y_pred):
    return tf.reduce_mean(tf.square(y_true - y_pred))


def make_train_step(model, optimizer):
    @tf.function
    def train_step(x, y):
        with tf.GradientTape() as tape:
            y_hat = model(x)
            loss = mse_loss(y, y_hat)
            if model.l2 > 0:                            # L2 penalty: lambda * sum ||W||^2
                loss += model.l2 * tf.add_n([tf.nn.l2_loss(W) for W in model.W])
        grads = tape.gradient(loss, model.trainable_variables)   # dL/dtheta via autodiff
        optimizer.apply_gradients(zip(grads, model.trainable_variables))
        return loss
    return train_step


def train(model, X_train, y_train, X_val, y_val, lr=1e-3, batch_size=64,
          epochs=200, patience=20, seed=42, verbose=False):
    """Mini-batch gradient descent with early stopping on validation loss."""
    optimizer = tf.keras.optimizers.Adam(learning_rate=lr)
    step = make_train_step(model, optimizer)
    ds = (tf.data.Dataset.from_tensor_slices((X_train, y_train))
          .shuffle(len(X_train), seed=seed, reshuffle_each_iteration=True)
          .batch(batch_size))
    history = {"train_loss": [], "val_loss": []}
    best, best_w, wait = np.inf, None, 0
    for ep in range(epochs):
        for xb, yb in ds:
            step(xb, yb)
        tr = float(mse_loss(y_train, model(X_train)))
        va = float(mse_loss(y_val, model(X_val)))
        history["train_loss"].append(tr)
        history["val_loss"].append(va)
        if verbose and ep % 10 == 0:
            print(f"epoch {ep:3d}  train {tr:.4f}  val {va:.4f}")
        if va < best - 1e-5:
            best, wait = va, 0
            best_w = [v.numpy() for v in model.trainable_variables]
        else:
            wait += 1
            if wait >= patience:
                break
    for v, w in zip(model.trainable_variables, best_w):   # restore best weights
        v.assign(w)
    history["best_epoch"] = int(np.argmin(history["val_loss"])) + 1
    return history
