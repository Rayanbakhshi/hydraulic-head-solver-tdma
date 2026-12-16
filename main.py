import numpy as np
import matplotlib.pyplot as plt


NX = 6
NY = 4
TOLERANCE = 1e-6


def tdma(lower, diagonal, upper, rhs):
    """Solve a tridiagonal system with the Thomas algorithm."""
    count = len(rhs)
    c_prime = np.zeros(count)
    d_prime = np.zeros(count)
    solution = np.zeros(count)

    c_prime[0] = upper[0] / diagonal[0]
    d_prime[0] = rhs[0] / diagonal[0]

    for i in range(1, count):
        denominator = diagonal[i] - lower[i] * c_prime[i - 1]
        c_prime[i] = upper[i] / denominator
        d_prime[i] = (rhs[i] - lower[i] * d_prime[i - 1]) / denominator

    solution[-1] = d_prime[-1]
    for i in range(count - 2, -1, -1):
        solution[i] = d_prime[i] - c_prime[i] * solution[i + 1]

    return solution


def make_grid():
    h = np.zeros((NY, NX))
    h[:, 0] = 5.0
    h[:, -1] = 0.0
    h[0, 1:-1] = [2.0, 1.0, 0.5, 0.4]
    h[-1, 1:-1] = [1.0, 0.5, 0.25, 0.1]
    return h


def sweep_columns(h):
    # Solve each vertical line from bottom to top, left to right.
    for column in range(1, NX - 1):
        rows = list(range(NY - 2, 0, -1))
        rhs = []
        for row in rows:
            value = h[row, column - 1] + h[row, column + 1]
            if row == NY - 2:
                value += h[NY - 1, column]
            if row == 1:
                value += h[0, column]
            rhs.append(value)

        count = len(rows)
        lower = np.full(count, -1.0)
        diagonal = np.full(count, 4.0)
        upper = np.full(count, -1.0)
        lower[0] = 0.0
        upper[-1] = 0.0
        h[rows, column] = tdma(lower, diagonal, upper, np.array(rhs))


def sweep_rows(h):
    # Solve each horizontal line from left to right, top to bottom.
    for row in range(1, NY - 1):
        columns = list(range(1, NX - 1))
        rhs = []
        for column in columns:
            value = h[row - 1, column] + h[row + 1, column]
            if column == 1:
                value += h[row, 0]
            if column == NX - 2:
                value += h[row, NX - 1]
            rhs.append(value)

        count = len(columns)
        lower = np.full(count, -1.0)
        diagonal = np.full(count, 4.0)
        upper = np.full(count, -1.0)
        lower[0] = 0.0
        upper[-1] = 0.0
        h[row, columns] = tdma(lower, diagonal, upper, np.array(rhs))


def maximum_normalized_residual(h):
    residuals = h[1:-1, 1:-1] - (
        h[1:-1, :-2]
        + h[1:-1, 2:]
        + h[:-2, 1:-1]
        + h[2:, 1:-1]
    ) / 4.0
    return np.max(np.abs(residuals))


def save_grid_plot(h):
    fig, ax = plt.subplots(figsize=(9, 6))

    for column in range(NX):
        ax.plot([column, column], [0, NY - 1], color="black", linewidth=2)
    for row in range(NY):
        ax.plot([0, NX - 1], [row, row], color="black", linewidth=2)

    for row in range(NY):
        for column in range(NX):
            boundary = row in (0, NY - 1) or column in (0, NX - 1)
            value = h[row, column]
            ax.text(
                column + 0.08,
                NY - 1 - row + 0.08,
                f"{value:g}" if boundary else f"{value:.4f}",
                color="blue" if boundary else "red",
                ha="left",
                va="bottom",
                fontsize=11,
            )

    ax.set_xlim(-0.15, NX - 0.15)
    ax.set_ylim(-0.15, NY - 0.15)
    ax.set_aspect("equal", adjustable="box")
    ax.axis("off")
    fig.tight_layout()
    fig.savefig("output_grid.png", dpi=200, bbox_inches="tight")
    plt.show()


def main():
    h = make_grid()

    first_column_rhs = np.array([6.0, 7.0])
    first_column = tdma(
        np.array([0.0, -1.0]),
        np.array([4.0, 4.0]),
        np.array([-1.0, 0.0]),
        first_column_rhs,
    )
    print("First-column check (bottom to top):", np.round(first_column, 4))

    residual = maximum_normalized_residual(h)
    iteration = 0
    while residual >= TOLERANCE:
        iteration += 1
        if iteration % 2 == 1:
            sweep_columns(h)
        else:
            sweep_rows(h)
        residual = maximum_normalized_residual(h)

    print(f"Iterations: {iteration}")
    print(f"Final maximum residual: {residual:.10e}")
    print("Hydraulic head (top row first):")
    print(np.array2string(h[1:-1, 1:-1], formatter={"float_kind": lambda v: f"{v:.4f}"}))
    save_grid_plot(h)


if __name__ == "__main__":
    main()
