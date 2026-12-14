#include "backtester.h"
#include <cassert>
#include <cmath>
#include <fstream>
#include <limits>
#include <stdexcept>

int main() {
    const double invalid[][3] = {
        {0, 0, 0}, {-1, 0, 0}, {10000, -0.1, 0},
        {10000, 1, 0}, {10000, 0, -1},
        {std::numeric_limits<double>::infinity(), 0, 0},
        {10000, std::numeric_limits<double>::quiet_NaN(), 0},
        {10000, 0, std::numeric_limits<double>::infinity()}
    };
    for (const auto& values : invalid) {
        bool rejected = false;
        try {
            Backtester candidate(values[0], values[1], values[2]);
        } catch (const std::invalid_argument&) {
            rejected = true;
        }
        assert(rejected);
    }

    const char* path = "repeat_signals.csv";
    {
        std::ofstream file(path);
        file << "timestamp,price,signal\n"
             << "2024-01-01,100,1\n2024-01-02,102,1\n"
             << "2024-01-03,101,0\n2024-01-04,105,1\r\n"
             << "2024-01-05,0,1\n2024-01-06,nan,1\n"
             << "2024-01-07,inf,1\n2024-01-08,99xyz,1\n"
             << "2024-01-09,100,2\n2024-01-10,100,1xyz\n";
    }
    Backtester engine(10000, 0.0005, 0);
    assert(engine.loadSignalsFromCSV(path));
    engine.runBacktest();
    const auto first = engine.getResults();
    assert(std::isfinite(first.finalEquity));
    assert(std::abs(first.finalEquity - 10084.0105) < 0.0001);
    engine.runBacktest();
    const auto second = engine.getResults();
    assert(std::abs(first.finalEquity - second.finalEquity) < 1e-9);
    assert(std::abs(first.sharpeRatio - second.sharpeRatio) < 1e-9);
    assert(first.totalTrades == second.totalTrades);
    Backtester delayed(10000, 0.0005, std::numeric_limits<double>::max());
    assert(delayed.loadSignalsFromCSV(path));
    delayed.runBacktest();
    assert(std::isfinite(delayed.getResults().finalEquity));
    std::remove(path);
    assert(!engine.loadSignalsFromCSV(path));
    engine.runBacktest();
    assert(engine.getResults().finalEquity == 0.0);
    assert(engine.getResults().totalTrades == 0);
}
