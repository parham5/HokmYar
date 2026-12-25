// وزن‌های شبکهٔ عصبی — خروجی خودکار از چک‌پوینت پایتون (training/nn_ai/model.export_ts_json).
// تا وقتی مدل آموزش‌دیده صادر نشده، policy=null است و موتور به PIMC برمی‌گردد.
export interface PackedMatrix { shape: [number, number]; data: string; scales: number[] }
export interface PackedPolicyNet {
  dim: number; hidden: number;
  mean: number[]; std: number[];
  W1: PackedMatrix; b1: number[]; W2: PackedMatrix; b2: number[];
  Wp: PackedMatrix; bp: number[]; Wv: PackedMatrix; bv: number[];
}
export interface PackedTrumpNet {
  dim: number; hidden: number;
  mean: number[]; std: number[];
  W1: PackedMatrix; b1: number[]; W2: PackedMatrix; b2: number[];
  Wo: PackedMatrix; bo: number[];
}
export interface PackedNet { policy: PackedPolicyNet | null; trump: PackedTrumpNet | null }
export const NEURAL_PACKED: PackedNet = { policy: null, trump: null };
