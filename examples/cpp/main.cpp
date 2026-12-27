// SPDX-License-Identifier: MIT
#include <slatetide.h>

#include <array>
#include <cmath>
#include <iostream>
#include <stdexcept>
#include <vector>

void check(int status) {
    if (status != ST_OK) throw std::runtime_error(st_error(status));
}

int main() {
    constexpr int n = 6;
    const std::array<double, 3 * n> score = {
        84, 75, 71, 62, 53, 45,
        68, 48, 87, 60, 79, 61,
        67, 80, 51, 74, 63, 89
    };
    // The plan borrows work.data(). Keep this allocation at a stable address.
    std::vector<st_column> work(n);
    st_plan plan{};
    check(st_prepare(&plan, n, score.data(), work.data()));

    double previous = 0;
    for (double budget : {0.0, 0.25, 1.0, 3.0, 9.0, 31.0}) {
        st_policy policy{};
        std::array<double, 3 * n> exposure{};
        check(st_solve(&plan, budget, 0.05, &policy));
        check(st_exposure(&plan, &policy, exposure.data()));
        double value = 0;
        for (size_t i = 0; i < score.size(); ++i) value += score[i] * exposure[i];
        std::cout << "budget " << budget << " mean " << value / 3.0 << '\n';
        if (value + 1e-9 < previous ||
            std::abs(st_divergence(&plan, &policy) - budget) > 1e-10)
            return 1;
        previous = value;
    }
}
