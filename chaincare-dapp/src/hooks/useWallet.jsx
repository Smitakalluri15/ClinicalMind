import React, { createContext, useContext, useState, useEffect } from 'react';
import { ethers } from 'ethers';
import { BASE_SEPOLIA_CHAIN_ID } from '../constants';

const WalletContext = createContext(null);

export function WalletProvider({ children }) {
  const [account, setAccount] = useState(null);
  const [balance, setBalance] = useState(null);
  const [chainId, setChainId] = useState(null);
  const [isConnected, setIsConnected] = useState(false);
  const [isConnecting, setIsConnecting] = useState(false);
  const [error, setError] = useState(null);

  const BASE_SEPOLIA_HEX = "0x14a34"; // 84532 in hex

  const switchChain = async () => {
    if (!window.ethereum) return false;
    try {
      await window.ethereum.request({
        method: "wallet_switchEthereumChain",
        params: [{ chainId: BASE_SEPOLIA_HEX }],
      });
      return true;
    } catch (switchError) {
      if (switchError.code === 4902) {
        try {
          await window.ethereum.request({
            method: "wallet_addEthereumChain",
            params: [
              {
                chainId: BASE_SEPOLIA_HEX,
                chainName: "Base Sepolia Testnet",
                rpcUrls: ["https://sepolia.base.org"],
                nativeCurrency: {
                  name: "Ether",
                  symbol: "ETH",
                  decimals: 18,
                },
                blockExplorerUrls: ["https://sepolia.basescan.org"],
              },
            ],
          });
          return true;
        } catch (addError) {
          throw new Error("Failed to add Base Sepolia network to MetaMask.");
        }
      } else {
        throw new Error("Failed to switch network. Please switch to Base Sepolia Testnet.");
      }
    }
  };

  const updateBalance = async (userAddress, providerInstance) => {
    try {
      const balanceBigInt = await providerInstance.getBalance(userAddress);
      const formatted = ethers.formatEther(balanceBigInt);
      setBalance(parseFloat(formatted).toFixed(4));
    } catch (err) {
      console.error("Error fetching balance:", err);
      setBalance("0.0000");
    }
  };

  const connectWallet = async () => {
    if (typeof window.ethereum === "undefined") {
      setError("MetaMask is not installed. Please install MetaMask to use this application.");
      return;
    }

    setIsConnecting(true);
    setError(null);

    try {
      const accounts = await window.ethereum.request({
        method: "eth_requestAccounts",
      });

      if (accounts.length === 0) {
        throw new Error("No accounts found. Please unlock MetaMask.");
      }

      const provider = new ethers.BrowserProvider(window.ethereum);
      const signer = await provider.getSigner();
      const address = await signer.getAddress();
      const network = await provider.getNetwork();
      const currentChainId = Number(network.chainId);

      setAccount(address);
      setChainId(currentChainId);

      if (currentChainId !== BASE_SEPOLIA_CHAIN_ID) {
        try {
          await switchChain();
          // After a successful switch, wait briefly and verify the new network state
          const updatedNetwork = await provider.getNetwork();
          setChainId(Number(updatedNetwork.chainId));
        } catch (switchErr) {
          setError(switchErr.message);
          setIsConnecting(false);
          return;
        }
      }

      await updateBalance(address, provider);
      setIsConnected(true);
    } catch (err) {
      console.error("Failed to connect wallet:", err);
      setError(err.message || "Failed to connect wallet");
    } finally {
      setIsConnecting(false);
    }
  };

  const disconnectWallet = () => {
    setAccount(null);
    setBalance(null);
    setChainId(null);
    setIsConnected(false);
    setError(null);
  };

  useEffect(() => {
    if (typeof window.ethereum === "undefined") return;

    const handleAccountsChanged = async (accounts) => {
      if (accounts.length === 0) {
        disconnectWallet();
      } else {
        const provider = new ethers.BrowserProvider(window.ethereum);
        setAccount(accounts[0]);
        await updateBalance(accounts[0], provider);
      }
    };

    const handleChainChanged = () => {
      window.location.reload();
    };

    window.ethereum.on("accountsChanged", handleAccountsChanged);
    window.ethereum.on("chainChanged", handleChainChanged);

    const checkConnection = async () => {
      try {
        const accounts = await window.ethereum.request({
          method: "eth_accounts",
        });
        if (accounts.length > 0) {
          const provider = new ethers.BrowserProvider(window.ethereum);
          const network = await provider.getNetwork();
          const currentChainId = Number(network.chainId);

          setAccount(accounts[0]);
          setChainId(currentChainId);
          setIsConnected(true);
          await updateBalance(accounts[0], provider);
        }
      } catch (err) {
        console.error("Error checking auto-connection:", err);
      }
    };

    checkConnection();

    return () => {
      if (window.ethereum.removeListener) {
        window.ethereum.removeListener("accountsChanged", handleAccountsChanged);
        window.ethereum.removeListener("chainChanged", handleChainChanged);
      }
    };
  }, []);

  return (
    <WalletContext.Provider
      value={{
        account,
        balance,
        chainId,
        isConnected,
        isConnecting,
        error,
        connectWallet,
        disconnectWallet,
      }}
    >
      {children}
    </WalletContext.Provider>
  );
}

export function useWallet() {
  const context = useContext(WalletContext);
  if (!context) {
    throw new Error("useWallet must be used within a WalletProvider");
  }
  return context;
}
