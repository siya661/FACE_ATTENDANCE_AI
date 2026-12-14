"""Terminal se training: python train.py
Camera ki zarurat nahi - dataset khud load hota hai (Olivetti faces)
aur agar internet nahi ho to synthetic faces khud ban jaate hain."""
import backend as bk

if __name__ == "__main__":
    bk.ensure_students()
    meta = bk.train(lambda p, m: print(f"[{int(p * 100):3d}%] {m}"))
    print("\n✅ Training complete")
    for k, v in meta.items():
        print(f"  {k}: {v}")
