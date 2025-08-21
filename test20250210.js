function factorial(n) {
    // 基本情况：如果n是0或1，则返回1
    if (n === 0 || n === 1) {
        return 1;
    }
    // 递归情况：n * (n-1)!
    return n * factorial(n - 1);
}

// 测试代码
console.log(factorial(5)); // 输出应为 120
function factorial(n) {
    // 基本情况：如果n是0或1，则返回1
    if (n === 0 || n === 1) {
        return 1;
    }
    // 递归情况：n * (n-1)!
    return n * factorial(n - 1);
}

// 测试代码
console.log(factorial(5)); // 输出应为 120