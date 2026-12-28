@echo off
cd /d "%~dp0"
where cargo >nul 2>nul || (echo Install Rust from https://rustup.rs first. & pause & exit /b 1)
rustup toolchain install stable-x86_64-pc-windows-gnu || (pause & exit /b 1)
if not exist libs mkdir libs
if not exist libs\imm32.dll copy /Y C:\Windows\System32\imm32.dll libs\
set RUSTFLAGS=-L native=libs
cargo +stable-x86_64-pc-windows-gnu run --release
pause
