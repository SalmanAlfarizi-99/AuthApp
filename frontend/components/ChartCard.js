// components/ChartCard.js
import React from 'react';
import { View, Text, Image, StyleSheet } from 'react-native';

export default function ChartCard({ title, base64 }) {
  return (
    <View style={styles.card}>
      <Text style={styles.title}>{title}</Text>
      {base64 ? (
        <Image
          source={{ uri: base64 }} // FIX: backend sudah beri full base64
          style={styles.image}
          resizeMode="contain"
        />
      ) : (
        <Text style={styles.notAvailable}>Gambar tidak tersedia</Text>
      )}
    </View>
  );
}

const styles = StyleSheet.create({
  card: {
    backgroundColor: '#fff',
    marginBottom: 20,
    borderRadius: 12,
    padding: 12,
    shadowColor: '#000',
    shadowOpacity: 0.1,
    shadowRadius: 6,
    elevation: 4,
  },
  title: {
    fontSize: 18,
    fontWeight: 'bold',
    marginBottom: 10,
    color: '#1f2937',
  },
  image: {
    width: '100%',
    height: 250,
    borderRadius: 8,
  },
  notAvailable: {
    textAlign: 'center',
    color: '#9ca3af',
    fontStyle: 'italic',
    fontSize: 14,
    paddingVertical: 20,
  },
});
