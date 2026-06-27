# Panduan Push ke GitHub

Jalankan dari folder utama project.

## 1. Inisialisasi Git

```bash
git init
```

## 2. Cek file yang akan masuk repository

```bash
git status
```

Pastikan folder `venv/` tidak masuk.

## 3. Tambahkan semua file

```bash
git add .
```

## 4. Commit pertama

```bash
git commit -m "Initial commit - Persona 5 Royal sentiment analyzer"
```

## 5. Hubungkan ke repository GitHub

Buat repository kosong di GitHub, lalu jalankan:

```bash
git remote add origin https://github.com/USERNAME/NAMA_REPOSITORY.git
```

Contoh:

```bash
git remote add origin https://github.com/FaisalAlrico/persona5-royal-sentiment-analyzer.git
```

## 6. Push ke GitHub

```bash
git branch -M main
git push -u origin main
```

## Catatan

Jika GitHub menolak karena file terlalu besar, biasanya penyebabnya adalah file model atau dataset.
Solusinya:
- gunakan Git LFS, atau
- exclude file besar melalui `.gitignore`, atau
- upload model/dataset sebagai release asset.
