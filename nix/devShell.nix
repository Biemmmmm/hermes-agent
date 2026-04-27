# nix/devShell.nix — Dev shell that delegates setup to each package
#
# Each package in inputsFrom exposes passthru.devShellHook — a bash snippet
# with stamp-checked setup logic. This file collects and runs them all.
{ inputs, ... }: {
  perSystem = { pkgs, system, ... }:
    let
      hermes-agent = inputs.self.packages.${system}.default;
      hermes-tui = inputs.self.packages.${system}.tui;
      hermes-web = inputs.self.packages.${system}.web;
      packages = [ hermes-agent hermes-tui hermes-web ];

      proxy = "http://127.0.0.1:7890";
    in {
      devShells.default = pkgs.mkShell {
        inputsFrom = packages;
        packages = with pkgs; [
          python312 uv nodejs_22 ripgrep git openssh ffmpeg
        ];

        # ── Network proxy (FlClash on host) ──
        HTTP_PROXY  = proxy;
        HTTPS_PROXY = proxy;
        http_proxy  = proxy;
        https_proxy = proxy;
        ALL_PROXY   = proxy;

        # ── Mainland mirrors ──
        UV_INDEX_URL           = "https://mirrors.aliyun.com/pypi/simple";
        NPM_CONFIG_REGISTRY    = "https://registry.npmmirror.com";

        shellHook = let
          hooks = map (p: p.passthru.devShellHook or "") packages;
          combined = pkgs.lib.concatStringsSep "\n" (builtins.filter (h: h != "") hooks);
        in ''
          echo "Hermes Agent dev shell"
          ${combined}
          echo "Ready. Run 'hermes' to start."
        '';
      };
    };
}
