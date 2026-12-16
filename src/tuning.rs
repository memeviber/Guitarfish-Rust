// SPSA-tunable search constants.

pub const RFP_DEPTH: i32 = 7;
pub const RFP_LINEAR: i32 = 75;
pub const RFP_QUAD: i32 = 5;
pub const RFP_IMPROVE: i32 = 25;

pub const RAZOR_DEPTH: i32 = 3;
pub const RAZOR_BASE: i32 = 180;
pub const RAZOR_PER_DEPTH: i32 = 120;

pub const NMP_MIN_DEPTH: i32 = 3;
pub const NMP_BASE: i32 = 3;
pub const NMP_DEPTH_DIV: i32 = 3;
pub const NMP_EVAL_DIV: i32 = 200;
pub const NMP_EVAL_MAX: i32 = 3;
pub const NMP_NONPAWN: i32 = 500;
pub const NMP_CLOCK: i32 = 80;

pub const FUTILITY_DEPTH: i32 = 6;
pub const FUTILITY_PER_DEPTH: i32 = 100;
pub const FUTILITY_BASE: i32 = 80;

pub const QUIET_FUTILITY_DEPTH: i32 = 4;
pub const QUIET_FUTILITY_PER_DEPTH: i32 = 2000;

pub const QUIET_COUNT_DEPTH: i32 = 7;

pub const HISTORY_BONUS_DEPTH_SQUARE: i32 = 24;
pub const HISTORY_BONUS_DEPTH_LINEAR: i32 = 40;
pub const HISTORY_BONUS_MAX: i32 = 1600;

pub const SINGULAR_DEPTH: i32 = 8;
pub const SINGULAR_MARGIN: i32 = 2;
pub const SINGULAR_REDUCTION: i32 = 3;

pub const PROBCUT_DEPTH: i32 = 5;
pub const PROBCUT_MARGIN: i32 = 180;
pub const PROBCUT_DEPTH_REDUCTION: i32 = 4;
pub const PROBCUT_TT_DEPTH_REDUCTION: i32 = 3;

pub const LMR_OFFSET_X100: i32 = 90;
pub const LMR_DIVISOR_X100: i32 = 215;
