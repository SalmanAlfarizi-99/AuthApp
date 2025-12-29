// services/api.js
import * as ImagePicker from 'expo-image-picker';
import * as FileSystem from 'expo-file-system';

const BASE_URL = 'http://10.47.9.72:8000'; // Ganti dengan IP lokal sesuai backend

// ==== Fungsi Ambil Gambar dari Kamera (Aman untuk APK build) ====
export const pickImage = async () => {
  let result = await ImagePicker.launchCameraAsync({
    mediaTypes: ImagePicker.MediaTypeOptions.Images,
    allowsEditing: true,
    quality: 0.5,
    cameraType: ImagePicker.CameraType.front,
    base64: true, // ✅ langsung minta base64
  });

  if (!result.canceled) {
    return result.assets[0]; // selalu ambil dari assets[0]
  }
  return null;
};

// ==== Fungsi Kirim ke Backend untuk Pengenalan Wajah ====
export const recognizeFace = async (image) => {
  try {
    let base64 = image.base64;

    // ✅ fallback kalau image.base64 null (umum di APK release Android)
    if (!base64 && image.uri) {
      base64 = await FileSystem.readAsStringAsync(image.uri, {
        encoding: FileSystem.EncodingType.Base64, // ← lebih aman pakai konstanta
      });
    }

    // ✅ validasi terakhir sebelum kirim
    if (!base64) {
      return { status: 'error', message: 'Gagal konversi gambar ke base64' };
    }

    const response = await fetch(`${BASE_URL}/auth/recognize`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ image: base64 }),
    });

    return await response.json();
  } catch (error) {
    console.error('Error recognizing face:', error);
    return { status: 'error', message: error.message };
  }
};

// ==== Simpan Log ====
export const saveLog = async (logData) => {
  try {
    const response = await fetch(`${BASE_URL}/api/save-log`, {
      method: 'POST',
      headers: {
        'Content-Type': 'application/json',
      },
      body: JSON.stringify(logData),
    });
    return await response.json();
  } catch (error) {
    console.error('Error saving log:', error);
    return { status: 'error', message: error.message };
  }
};


// ==== URL CSV Log ====
export const getLogsCsvUrl = () => `${BASE_URL}/api/logs/csv`;

// ==== Hapus Log ====
export const deleteLog = async (timestamp) => {
  try {
    const response = await fetch(`${BASE_URL}/api/delete-log`, {
      method: 'DELETE',
      headers: {
        'Content-Type': 'application/json',
      },
      body: JSON.stringify({ waktu: timestamp }),
    });
    return await response.json();
  } catch (error) {
    console.error('Error deleting log:', error);
    return { status: 'error', message: error.message };
  }
};

// ==== Ambil Semua Log ====
export const getLogs = async () => {
  try {
    const response = await fetch(`${BASE_URL}/api/logs`);
    const contentType = response.headers.get('content-type');

    if (contentType && contentType.includes('application/json')) {
      return await response.json();
    } else {
      const text = await response.text(); // log respons raw
      console.error('Response bukan JSON:', text);
      return [];
    }
  } catch (error) {
    console.error('Error fetching logs:', error);
    return [];
  }
};

// ==== Ambil Data Evaluasi ====
export const getEvaluation = async (nama) => {
  try {
    const response = await fetch(
      `${BASE_URL}/api/evaluation?nama=${encodeURIComponent(nama)}`
    );
    return await response.json();
  } catch (error) {
    console.error('Gagal mengambil data evaluasi:', error);
    return null;
  }
};
