"""ML Book Notes #26 | Batch Normalisation vs Layer Normalisation.

Run: python -m pip install numpy
     python ML_Book_Notes_26.py

Rows are samples, columns are hidden features. These are illustrative
activations, not customer records. We use population variance (ddof=0),
epsilon=1e-5, and the default affine transform (gamma=1, beta=0).
This is a forward-pass demonstration, not a trained model.
"""
import numpy as np

EPS = 1e-5


def normalise(x, axis):
    """axis=0: across rows (BatchNorm training); axis=1: across features."""
    mean = x.mean(axis=axis, keepdims=True)
    var = x.var(axis=axis, keepdims=True)
    return (x - mean) / np.sqrt(var + EPS)


def main():
    np.set_printoptions(precision=4, suppress=True)
    x = np.array([[2., 4., 6.],    # A: kept fixed in both batches
                  [4., 6., 8.],    # B
                  [6., 8., 10.]])  # C
    changed = x.copy()
    changed[2] = [0., 2., 4.]       # Replace C with D, keeping A and B fixed.
    for name, batch in [('ABC', x), ('ABD', changed)]:
        print(f'Batch {name}:\n{batch}')
        print('Column means:', batch.mean(axis=0))
        print('Row means:   ', batch.mean(axis=1))
        print('BatchNorm during training:\n', normalise(batch, axis=0))
        print('LayerNorm over features:\n', normalise(batch, axis=1))

    # A's third feature (6) is the same input in both batches.
    bn = [normalise(t, 0)[0, 2] for t in (x, changed)]
    ln = [normalise(t, 1)[0, 2] for t in (x, changed)]
    print(f'BatchNorm (training): {bn[0]:+.4f} -> {bn[1]:+.4f}')
    print(f'LayerNorm:            {ln[0]:+.4f} -> {ln[1]:+.4f}')
    np.testing.assert_allclose(bn, [-2 / np.sqrt(8 / 3 + EPS), 0.0])
    np.testing.assert_allclose(ln, [2 / np.sqrt(8 / 3 + EPS)] * 2)

    # Evaluation: use the same frozen statistics for both batches.
    # These are example stored values, not estimates from a trained network.
    running_mean = np.array([4., 6., 8.])
    running_var = np.array([3., 3., 3.])

    def batch_norm_eval(batch):
        return (batch - running_mean) / np.sqrt(running_var + EPS)

    a_eval = batch_norm_eval(x)[0]
    np.testing.assert_allclose(a_eval, batch_norm_eval(changed)[0])
    print('BatchNorm (fixed evaluation statistics), A in both batches:', a_eval)

    # For a [batch, tokens, hidden] tensor, LayerNorm over the last
    # dimension normalises each token independently of the others.
    tokens = np.stack([x, changed])
    np.testing.assert_allclose(normalise(tokens, -1)[0], normalise(x, 1))
    print('All checks passed.')


if __name__ == '__main__':
    main()
