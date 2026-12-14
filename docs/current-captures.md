# Studio captures · 0.1.1.dev0

These images show the recorded Studio before the all-channel validation panel, captured with headless Chrome 157 at 1280 × 800 and 390 × 844 CSS pixels. To reproduce, start `python -m photonsmith studio --port 0`, open its loopback URL, select **1550 nm · refined +1**, and select **Simulate**. The displayed target-order efficiency was 93.6%, transmitted power 96.4%, and power balance 1.00000. The separate 76.5% ML estimate is a surrogate prediction, not the simulated result.

- [Desktop capture](studio-0.1.1-dev.png): SHA-256 `21e90765f060d9a343631aa96bacbd843e926bc43bbf323dee34df7462c450f3`.
- [Phone-width capture](studio-phone-0.1.1-dev.png): SHA-256 `069923df6db24ba9cfb9e17f367a5a1bc9efa40a15500d4309198c7c578c4a74`.

The captures use the project's 2D, lossless, constant-index model. They do not establish physical device performance or numerical convergence. They are source-preview captures, not an independently captured installed wheel. The earlier [studio image](studio.png) is retained as historical release evidence.

Rendered source SHA-256: `web/index.html` `8cd1fdd330ddd28cc435b519b908b8aee3a4d147d39bd4fd0beca003c808d20c`; `web/style.css` `f0ca4fe0274eb33d38febf5cb11f3a3ac0b6811a5a61b9235083b332f40064a8`; `web/app.js` `1f7bcfd87dbc31329b2f336a00ccbe64e2bbe8eda78130286a8d5605c2055ba0`.
