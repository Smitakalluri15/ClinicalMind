export const BASE_SEPOLIA_CHAIN_ID = 84532;

export const CONTRACT_ADDRESSES = {
  donationManager: "0x0000000000000000000000000000000000000000",
  donorBadge: "0x0000000000000000000000000000000000000000",
  gaslessRelayer: "0x0000000000000000000000000000000000000000" // Relayer placeholder for future AA relayer integration
};

export const API_BASE_URL = import.meta.env.VITE_API_URL || "http://localhost:8000";
