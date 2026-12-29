/**
 * Cross-platform PWA haptic feedback helper.
 *
 * - Android / supporting browsers: uses `navigator.vibrate()` with distinct patterns.
 * - iOS 17.4+ Safari & Home Screen PWAs: triggers Apple's native Taptic Engine tick
 *   via a hidden `<input type="checkbox" switch>` toggled inside a user gesture.
 */

export type HapticKind = 'tap' | 'medium' | 'success' | 'warning' | 'error';

let iosSwitchLabel: HTMLLabelElement | null = null;

function isIOS(): boolean {
  if (typeof navigator === 'undefined') return false;
  return (
    /iPad|iPhone|iPod/.test(navigator.userAgent) ||
    (navigator.platform === 'MacIntel' && navigator.maxTouchPoints > 1)
  );
}

function triggerIOSSwitchHaptic(): void {
  if (typeof document === 'undefined') return;
  try {
    if (!iosSwitchLabel) {
      const label = document.createElement('label');
      label.setAttribute('aria-hidden', 'true');
      label.style.position = 'fixed';
      label.style.opacity = '0';
      label.style.pointerEvents = 'none';
      label.style.width = '1px';
      label.style.height = '1px';
      label.style.overflow = 'hidden';
      label.style.top = '-100px';
      label.style.left = '-100px';

      const input = document.createElement('input');
      input.type = 'checkbox';
      input.setAttribute('switch', '');
      input.tabIndex = -1;

      label.appendChild(input);
      document.body.appendChild(label);
      iosSwitchLabel = label;
    }
    iosSwitchLabel.click();
  } catch {
    // Ignore on unsupported WebViews
  }
}

const ANDROID_PATTERNS: Record<HapticKind, number | number[]> = {
  tap: 10,
  medium: 20,
  success: [14, 35, 22],
  warning: [18, 25, 18],
  error: [35, 30, 45],
};

export function triggerHaptic(kind: HapticKind = 'tap'): void {
  if (typeof navigator !== 'undefined' && typeof navigator.vibrate === 'function') {
    try {
      navigator.vibrate(ANDROID_PATTERNS[kind]);
      return;
    } catch {
      // Fall through
    }
  }
  if (isIOS()) {
    triggerIOSSwitchHaptic();
  }
}
